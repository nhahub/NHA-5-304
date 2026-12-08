import re
import sys
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split


UNIT_RULES = {"id": "", "age": "", "height": "cm", "weight": "kg", "ap_hi": "", "ap_lo": ""}  # allowed unit text


GENDER_MAP = {"1": 1, "f": 1, "female": 1, "2": 2, "m": 2, "male": 2}


YES_NO_MAP = {"1": 1, "0": 0, "yes": 1, "y": 1, "no": 0, "n": 0}


LEVEL_CODES = [1, 2, 3]                  # cholesterol, gluc: 1 normal, 2 above normal, 3 well above normal


TARGET = "cardio"


YEAR_LIMIT = 200              # values <= 200 are years; adult ages in days are in the thousands


MIN_AGE, MAX_AGE = 18, 100    # adult clinical range in years


LIMITS = {
    "height": (120, 220),     # adult height (cm)
    "weight": (30, 200),      # adult body weight (kg)
    "ap_hi":  (70, 250),      # adult systolic BP (mmHg)
    "ap_lo":  (40, 150),      # adult diastolic BP (mmHg)
}


BP_TINY_RANGE = (1, 29)       # missing trailing zero: 12 -> 120, 8 -> 80


BP_HUGE_CUTOFF = 300          # extra trailing zero(s): 1200 -> 120, 11000 -> 110


MAX_DIV10_PASSES = 2          # remove at most two trailing zeros


MIN_PULSE_PRESSURE = 10       # ap_hi - ap_lo <= 10 mmHg is physiologically impossible


CONVERT_HEIGHT_INCHES = False # ambiguous 50-85 heights: False = NaN (no guessing); True = inches * 2.54


INCH_RANGE = (50, 85)


BMI_MIN, BMI_MAX = 10, 70     # wide range keeps rare but real patients (BMI 60-70)


HIGH_BMI_FLOOR = 60           # only used to report how many very-high-BMI patients are kept


COPY_ERROR_TOL = 1.0          # |height - weight| <= 1 catches copy errors (e.g., 164 cm & 164 kg)


TINY_HEIGHT_CUTOFF = 140      # adults < 140 cm with extreme BMI point to a height typo or h/w swap


SWAP_HEIGHT_RANGE = (145, 210)


SWAP_BMI_RANGE = (15, 60)


AUTO_SWAP_HEIGHT_WEIGHT = False   # False = clear both values (no guessing); True = swap them


BASE_FEATURES = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
                 "cholesterol", "gluc", "smoke", "alco", "active"]   # 'id' is never a model feature


def to_number(s: pd.Series, allowed_units: str = "") -> tuple:
    """Parse plain numbers (plus optional known units like 'cm'/'kg') strictly; reject anything else as NaN.

    Returns (numbers as float, list of rejected text values), so that ambiguous strings such as
    "1,70" become NaN instead of silently grabbing "1".
    """
    s_clean = s.astype("string").str.strip()
    strict_pattern = (
        rf"^(-?\d+(?:\.\d+)?)\s*(?:{allowed_units})?$"
        if allowed_units
        else r"^(-?\d+(?:\.\d+)?)$"
    )
    extracted = s_clean.str.extract(strict_pattern, expand=False)
    rejected = s_clean[s_clean.notna() & extracted.isna()].unique().tolist()
    return pd.to_numeric(extracted, errors="coerce").astype("float64"), rejected


def map_labels(s: pd.Series, mapping: dict) -> pd.Series:
    """Map text labels to numeric codes (case, spaces and a trailing '.0' are ignored); unknown labels -> NaN."""
    text = s.astype("string").str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
    return pd.Series([mapping.get(t, np.nan) if isinstance(t, str) else np.nan for t in text.astype(object)],
                     index=s.index, dtype="float64")


def standardize_formats(data: pd.DataFrame, logger=None, verbose: bool = True) -> pd.DataFrame:
    """Turn raw text into numbers and codes; used on the training data here and on new patients later.

    1. split "120/80" strings in ap_hi (ap_lo is filled only where it is missing)
    2. strict number parser with the allowed units (cm, kg)
    3. gender labels -> 1 (female) / 2 (male)
    4. yes/no lifestyle columns -> 1 / 0
    5. cholesterol and gluc: only codes 1, 2, 3 are valid (-1 and 4 become NaN); cardio must be 0 or 1
    Columns that are absent (for example `id` and `cardio` for a new patient) are skipped.
    Returns a new DataFrame; the input is not changed.
    """
    data = data.copy()
    step = "Cell 9 text and formats"

    # 1. Split combined "systolic/diastolic" blood pressure strings in 'ap_hi' (e.g., "120/80")
    if "ap_hi" in data.columns:
        if "ap_lo" not in data.columns:
            data["ap_lo"] = np.nan
        hi_text = data["ap_hi"].astype("string")
        slash = hi_text.str.contains("/", na=False)
        if slash.any():
            data[["ap_hi", "ap_lo"]] = data[["ap_hi", "ap_lo"]].astype("object")
            parts = hi_text[slash].str.split("/", n=1, expand=True)
            before_hi, before_lo = data["ap_hi"].copy(), data["ap_lo"].copy()
            data.loc[slash, "ap_hi"] = parts[0].str.strip()

            # Only fill 'ap_lo' where it is currently missing so existing values aren't blindly overwritten
            lo_missing_at_slash = data.loc[slash, "ap_lo"].isna()
            fill_idx = lo_missing_at_slash[lo_missing_at_slash].index
            data.loc[fill_idx, "ap_lo"] = parts.loc[fill_idx, 1].str.strip()

            lo_present_idx = lo_missing_at_slash[~lo_missing_at_slash].index
            conflicts = (data.loc[lo_present_idx, "ap_lo"].astype("string").str.strip()
                         != parts.loc[lo_present_idx, 1].str.strip()).sum()
            if logger is not None:
                logger.record(step, "split 'hi/lo' text", "ap_hi", slash, before_hi, data["ap_hi"],
                              "kept the number before '/'", "ap_hi held a full reading such as '120/80'")
                logger.record(step, "split 'hi/lo' text", "ap_lo", data.index.isin(fill_idx), before_lo,
                              data["ap_lo"], "filled with the number after '/'",
                              "ap_lo was empty and the full reading was in ap_hi")
            if verbose:
                print(f"Fixed 'hi/lo' blood pressure strings: {slash.sum():,} "
                      f"(filled missing ap_lo: {len(fill_idx):,}, conflicts kept: {conflicts:,})")

    # 2. Strict number parser (rejects ambiguous strings like "1,70" instead of silently grabbing "1")
    if verbose:
        print("\n=== NUMERIC CONVERSION REPORT ===")
    for c, units in UNIT_RULES.items():
        if c not in data.columns:
            continue
        new_col, rejected = to_number(data[c], allowed_units=units)
        new_nan = data[c].notna() & new_col.isna()
        if logger is not None:
            if units:
                had_unit = data[c].astype("string").str.contains(r"[a-zA-Z]", na=False) & new_col.notna()
                logger.record(step, "unit text removed", c, had_unit, data[c], new_col, f"'170 {units}' -> 170",
                              "the unit is already known from the column", keep_cells=False)
            logger.record(step, "unreadable number", c, new_nan, data[c], new_col, "-> NaN",
                          "text that is not a plain number cannot be read safely")
        if verbose:
            print(f"{c:8s}: {int(new_nan.sum()):4d} new NaNs created"
                  + (f" | rejected text: {rejected[:5]}" if rejected else ""))
        data[c] = new_col

    # 3. Standardize gender labels ('1'/'f'/'female' -> 1, '2'/'m'/'male' -> 2)
    # 4. Standardize yes/no and 1/0 lifestyle columns ('smoke', 'alco', 'active')
    label_rules = [("gender", GENDER_MAP, ["1", "2"])] + [(c, YES_NO_MAP, ["0", "1"]) for c in ["smoke", "alco", "active"]]
    for c, mapping, canonical in label_rules:
        if c not in data.columns:
            continue
        text = data[c].astype("string").str.strip().str.lower()
        codes = map_labels(data[c], mapping)
        if logger is not None:
            logger.record(step, "label spelling unified", c, text.notna() & ~text.isin(canonical) & codes.notna(),
                          data[c], codes, "text label -> code", "the same answer was written in several ways",
                          keep_cells=False)
            logger.record(step, "unknown label", c, text.notna() & codes.isna(), data[c], codes, "-> NaN",
                          "the label is not one of the known spellings")
        data[c] = codes

    # 5. Standardize ordinal lab scores ('cholesterol', 'gluc') and target ('cardio')
    # Domain choice: The clinical scale defines 1 = normal, 2 = above normal, 3 = well above normal.
    # Codes like -1 and 4 in 'cholesterol' are invalid/unmapped system error codes rather than true
    # medical levels, so we treat them as missing (NaN) to avoid feeding fake numeric order into models.
    for c, valid_codes in [("cholesterol", LEVEL_CODES), ("gluc", LEVEL_CODES), (TARGET, [0, 1])]:
        if c not in data.columns:
            continue
        num = pd.to_numeric(data[c].astype("string").str.strip(), errors="coerce").astype("float64")
        codes = num.where(num.isin(valid_codes))
        if logger is not None:
            logger.record(step, "invalid code", c, data[c].notna() & codes.isna(), data[c], codes, "-> NaN",
                          f"only {valid_codes} are valid codes")
        data[c] = codes
    return data


def convert_age_to_years(data: pd.DataFrame, logger=None, verbose: bool = True) -> pd.DataFrame:
    """Turn `age` (days in most rows, whole years in some) into one `age_years` column and drop `age`.

    Values <= YEAR_LIMIT are already years; larger values are days and are divided by 365.25.
    Ages outside [MIN_AGE, MAX_AGE] years become NaN (no guessing). A new patient may give
    `age_years` directly; then only the range check is applied. Returns a new DataFrame.
    """
    data = data.copy()
    step = "Cell 10 age"
    if "age" in data.columns:
        # 0. Ensure 'age' is numeric; if still text, inspect and safely parse it
        if not pd.api.types.is_numeric_dtype(data["age"]):
            if verbose:
                print(f"Note: 'age' arrived as '{data['age'].dtype}' — parsing text to numeric...")
            raw_str = data["age"].astype("string").str.strip()
            # Strip commas and optional year/day unit labels before converting
            cleaned_str = raw_str.str.replace(",", "", regex=False)
            extracted = cleaned_str.str.extract(
                r"^(-?\d+(?:\.\d+)?)\s*(?:years?|yrs?|y/o|yo|y|days?|d)?$",
                flags=re.IGNORECASE,
                expand=False,
            )
            age_num = pd.to_numeric(extracted, errors="coerce").astype("float64")
            still_failed = raw_str.notna() & age_num.isna()
            if verbose and still_failed.any():
                print(f"  Unparseable strings turned to NaN ({still_failed.sum():,} rows):")
                print("   ", raw_str[still_failed].value_counts().head(10).to_dict())
            if logger is not None:
                logger.record(step, "unreadable age", "age", still_failed, data["age"], age_num, "-> NaN",
                              "text that is not a number of days or years")
        else:
            age_num = data["age"].astype("float64")

        # 1. Separate year-scale vs. day-scale rows & prove YEAR_LIMIT sits in an empty gap
        in_days = age_num > YEAR_LIMIT
        in_years = age_num.between(0, YEAR_LIMIT, inclusive="right")
        non_pos = age_num <= 0
        if verbose:
            n_valid = age_num.notna().sum()
            print(f"Rows in years (0 < x <= {YEAR_LIMIT}): {in_years.sum():,} ({in_years.sum() / n_valid:.1%})"
                  + (f" | range: {age_num[in_years].min():.0f}–{age_num[in_years].max():.0f}" if in_years.any() else ""))
            print(f"Rows in days  (> {YEAR_LIMIT})     : {in_days.sum():,} ({in_days.sum() / n_valid:.1%})"
                  + (f" | range: {age_num[in_days].min():.0f}–{age_num[in_days].max():.0f}" if in_days.any() else ""))
            if non_pos.any():
                print(f"Rows with non-positive age (<= 0): {non_pos.sum():,}")

        # 2. Convert days directly to years (no round-trip); keep 1-decimal precision for day-rows
        age_years = age_num.where(~in_days, age_num / 365.25).round(1)
        if logger is not None:
            logger.record(step, "days -> years", "age", in_days, age_num, age_years, "divided by 365.25",
                          "most rows store age in days, some in years", keep_cells=False)
        data["age_years"] = age_years

        # 3. Drop the redundant 'age' (days) column to prevent duplicate features in modeling
        data = data.drop(columns="age")
    elif "age_years" in data.columns:
        data["age_years"] = pd.to_numeric(data["age_years"], errors="coerce").astype("float64")
    else:
        raise KeyError("An 'age' (days or years) or 'age_years' column is required.")

    # 4. Flag and null out impossible ages (excluding pre-existing NaNs from the count)
    bad_age = data["age_years"].notna() & ~data["age_years"].between(MIN_AGE, MAX_AGE)
    if verbose:
        print(f"Already missing before filter    : {data['age_years'].isna().sum():,}")
        print(f"Impossible ages (<{MIN_AGE} or >{MAX_AGE}) -> NaN: {bad_age.sum():,}")
        if bad_age.any():
            print(f"  Sample flagged values          : {sorted(data.loc[bad_age, 'age_years'].unique().tolist())[:10]}")
    if logger is not None:
        logger.record(step, f"age outside [{MIN_AGE}, {MAX_AGE}] years", "age_years", bad_age, data["age_years"],
                      data["age_years"].where(~bad_age), "-> NaN", "not a plausible adult age")
    data.loc[bad_age, "age_years"] = np.nan
    return data


def clean_body_and_bp(data: pd.DataFrame, logger=None, verbose: bool = True):
    """Clean height, weight and blood pressure: rescue clear typos first, then set impossible values to NaN.

    Order: ambiguous heights -> BP sign fix -> BP missing trailing zero (x10) -> BP extra trailing
    zero(s) (/10, only when the number really ends in 0) -> guarded systolic/diastolic swap ->
    range limits -> impossible pulse pressure. Nothing is invented: a value that no clear rule can
    fix becomes NaN. Returns (cleaned DataFrame, audit dict of counts).
    """
    data = data.copy()
    step = "Cell 11 height, weight, blood pressure"
    cols = [c for c in LIMITS if c in data.columns]

    def note(rule, column, mask, before, after, action, reason):
        """Send one rule to the logger (if any)."""
        if logger is not None:
            logger.record(step, rule, column, mask, before, after, action, reason)

    # 0. Ensure numeric float64 dtype (prevents TypeError if any column is text or nullable Int64)
    for c in cols:
        if not pd.api.types.is_numeric_dtype(data[c]):
            if verbose:
                print(f"Note: '{c}' arrived as '{data[c].dtype}' — coercing to numeric.")
            data[c] = pd.to_numeric(data[c], errors="coerce")
        data[c] = data[c].astype("float64")

    audit = {}

    # 1. HEIGHT: Handle ambiguous 50–85 values explicitly (meters 1–3 rule removed: 0 rows in data audit)
    if "height" in data.columns:
        ambig_height = data["height"].between(*INCH_RANGE)
        audit["Height in ambiguous 50–85 range"] = f"{ambig_height.sum():,}"
        if CONVERT_HEIGHT_INCHES and ambig_height.any():
            new_height = data["height"].where(~ambig_height, (data["height"] * 2.54).round(1))
            note("ambiguous height read as inches", "height", ambig_height, data["height"], new_height,
                 "x 2.54", "CONVERT_HEIGHT_INCHES = True")
            data["height"] = new_height
            audit["  -> Converted assuming inches (* 2.54)"] = f"{ambig_height.sum():,}"
        else:
            audit["  -> Left unconverted (set to NaN below; no guessing)"] = f"{ambig_height.sum():,}"

    # 2. BLOOD PRESSURE MAGNITUDE RESCUE (sign fix -> missing trailing zero x10 -> extra trailing zero(s) /10)
    neg_counts, tiny_counts, huge_counts, left_huge = {}, {}, {}, {}
    for c in [c for c in ["ap_hi", "ap_lo"] if c in data.columns]:
        v = data[c].copy()

        neg_mask = v < 0
        new_v = v.abs()
        note("sign flip", c, neg_mask, v, new_v, "minus sign removed", "blood pressure cannot be negative")
        neg_counts[c], v = int(neg_mask.sum()), new_v

        tiny_mask = v.between(*BP_TINY_RANGE)
        new_v = v.where(~tiny_mask, v * 10)
        note("missing trailing zero", c, tiny_mask, v, new_v, "x 10",
             f"{BP_TINY_RANGE[0]}-{BP_TINY_RANGE[1]} mmHg is impossible; a dropped final 0 (12 -> 120) is the clear typo")
        tiny_counts[c], v = int(tiny_mask.sum()), new_v

        # Extra trailing zero(s): divide by 10 ONLY when the number ends in 0 (1200 -> 120, 11000 -> 110).
        # The original rule also divided numbers such as 16020, 1409 or 906 and then rounded them
        # (16020 -> 160.2 -> 160): that invents a value, so such numbers are left alone and become
        # NaN at the range check below.
        v_before_huge = v.copy()
        huge_mask_any = pd.Series(False, index=v.index)
        for _ in range(MAX_DIV10_PASSES):
            huge_mask = (v > BP_HUGE_CUTOFF) & (v % 10 == 0)
            huge_mask_any |= huge_mask
            v = v.where(~huge_mask, v / 10)
        note("extra trailing zero(s)", c, huge_mask_any, v_before_huge, v, "/ 10 (or / 100)",
             f"> {BP_HUGE_CUTOFF} mmHg is impossible; the number ends in 0, so an extra 0 is the clear typo")
        huge_counts[c] = int(huge_mask_any.sum())
        left_huge[c] = int((v > BP_HUGE_CUTOFF).sum())

        rounded = v.round()
        note("rounded to whole mmHg", c, v.notna() & (rounded != v), v, rounded, "rounded",
             "blood pressure is recorded in whole mmHg")
        data[c] = rounded

    if neg_counts:
        audit["BP negative signs fixed (abs)"] = (
            f"{sum(neg_counts.values()):,} (hi: {neg_counts.get('ap_hi', 0):,}, lo: {neg_counts.get('ap_lo', 0):,})"
        )
        audit[f"BP tiny values ({BP_TINY_RANGE[0]}–{BP_TINY_RANGE[1]}) scaled x10"] = (
            f"{sum(tiny_counts.values()):,} (hi: {tiny_counts.get('ap_hi', 0):,}, lo: {tiny_counts.get('ap_lo', 0):,})"
        )
        audit[f"BP huge values (>{BP_HUGE_CUTOFF}) ending in 0 scaled /10 (<=2x)"] = (
            f"{sum(huge_counts.values()):,} (hi: {huge_counts.get('ap_hi', 0):,}, lo: {huge_counts.get('ap_lo', 0):,})"
        )
        audit["  -> huge values NOT ending in 0 (NaN at range check)"] = (
            f"{sum(left_huge.values()):,} (hi: {left_huge.get('ap_hi', 0):,}, lo: {left_huge.get('ap_lo', 0):,})"
        )

    # 3. GUARDED SWAP: Swap ap_hi / ap_lo ONLY if both values are clinically valid in their swapped roles
    #    Prevents garbage values (e.g., 0/80 or 120/300) from corrupting a valid partner reading
    if {"ap_hi", "ap_lo"} <= set(data.columns):
        hi_min, hi_max = LIMITS["ap_hi"]
        lo_min, lo_max = LIMITS["ap_lo"]
        swap_mask = (
            (data["ap_hi"] < data["ap_lo"])
            & data["ap_lo"].between(hi_min, hi_max)
            & data["ap_hi"].between(lo_min, lo_max)
        )
        before_hi, before_lo = data["ap_hi"].copy(), data["ap_lo"].copy()
        data.loc[swap_mask, ["ap_hi", "ap_lo"]] = data.loc[swap_mask, ["ap_lo", "ap_hi"]].to_numpy()
        for c, before in [("ap_hi", before_hi), ("ap_lo", before_lo)]:
            note("systolic/diastolic swapped", c, swap_mask, before, data[c], "values exchanged",
                 "ap_hi < ap_lo while both fit the other role: the two boxes were filled the wrong way round")
        audit["BP systolic/diastolic pairs swapped (guarded)"] = f"{swap_mask.sum():,}"

    # 4. APPLY CLINICAL RANGE LIMITS (out-of-range -> NaN)
    for c in cols:
        low, high = LIMITS[c]
        out_of_range = data[c].notna() & ~data[c].between(low, high)
        note(f"outside [{low}, {high}]", c, out_of_range, data[c], data[c].where(~out_of_range), "-> NaN",
             "outside the adult clinical range and no clear typo rule fixes it")
        audit[f"{c} outside [{low}, {high}] -> NaN"] = f"{out_of_range.sum():,}"
        data.loc[out_of_range, c] = np.nan

    # 5. REMOVE IMPOSSIBLE BP PAIRS (equal/inverted or pulse pressure <= MIN_PULSE_PRESSURE)
    if {"ap_hi", "ap_lo"} <= set(data.columns):
        pulse_pressure = data["ap_hi"] - data["ap_lo"]
        both_present = data["ap_hi"].notna() & data["ap_lo"].notna()
        bad_eq_or_inv = both_present & (pulse_pressure <= 0)
        bad_narrow_pp = both_present & (pulse_pressure > 0) & (pulse_pressure <= MIN_PULSE_PRESSURE)
        bad_pair = bad_eq_or_inv | bad_narrow_pp
        for c in ["ap_hi", "ap_lo"]:
            note(f"pulse pressure <= {MIN_PULSE_PRESSURE}", c, bad_pair, data[c], data[c].where(~bad_pair), "-> NaN",
                 "ap_hi - ap_lo must be above the clinical floor; we cannot tell which of the two is wrong")
        data.loc[bad_pair, ["ap_hi", "ap_lo"]] = np.nan
        audit["BP pairs with ap_hi <= ap_lo -> NaN"] = f"{bad_eq_or_inv.sum():,}"
        audit[f"BP pairs with 0 < pulse_pressure <= {MIN_PULSE_PRESSURE} -> NaN"] = f"{bad_narrow_pp.sum():,}"

    return data, audit


def check_bmi_consistency(data: pd.DataFrame, logger=None, verbose: bool = True):
    """Find height/weight pairs that give an impossible BMI and fix them by pattern (no invented values).

    Patterns: 1) height copied into weight -> weight = NaN; 2) tiny height + big weight that look
    swapped -> both NaN (or swapped if AUTO_SWAP_HEIGHT_WEIGHT); 3) tiny height -> height = NaN;
    4) anything else impossible -> both NaN. Real patients with a BMI of 60-70 are kept.
    Returns (cleaned DataFrame, table of flagged rows before the fix, dict of counts).
    """
    data = data.copy()
    step = "Cell 12 BMI consistency"
    if not {"height", "weight"} <= set(data.columns):
        return data, pd.DataFrame(), {}

    # 1. Compute temporary BMI and candidate swapped BMI
    bmi_tmp     = data["weight"] / (data["height"].replace(0, np.nan) / 100) ** 2
    swapped_bmi = data["height"] / (data["weight"].replace(0, np.nan) / 100) ** 2
    has_both    = bmi_tmp.notna()

    # 2. Classify every suspicious row into a mutually exclusive pattern
    near_equal = has_both & ((data["height"] - data["weight"]).abs() <= COPY_ERROR_TOL)

    # Pattern 1: Normal height copied into weight (e.g., 164/164, 155/155, 159/159)
    copy_err = near_equal & (data["height"] >= TINY_HEIGHT_CUTOFF)

    # Out-of-range BMI (< BMI_MIN or > BMI_MAX)
    bad_bmi = has_both & ~bmi_tmp.between(BMI_MIN, BMI_MAX)

    # Pattern 2: Tiny height + big weight where swapping produces a realistic height & BMI
    swap_candidate = (
        bad_bmi
        & ~near_equal
        & (data["height"] < TINY_HEIGHT_CUTOFF)
        & (data["weight"] > data["height"])
        & data["weight"].between(*SWAP_HEIGHT_RANGE)
        & swapped_bmi.between(*SWAP_BMI_RANGE)
    )

    # Pattern 3: Tiny height (< 140 cm) + extreme BMI where swapping does NOT fix it
    tiny_h_only = bad_bmi & ~near_equal & ~swap_candidate & (data["height"] < TINY_HEIGHT_CUTOFF)

    # Pattern 4: Everything else impossible (BMI < 10, tiny near-equal like 122/123, or normal height with BMI > 70)
    other_bad = (bad_bmi | near_equal) & ~copy_err & ~swap_candidate & ~tiny_h_only

    flagged = copy_err | swap_candidate | tiny_h_only | other_bad

    # 3. Audit & inspect ALL flagged rows BEFORE modifying the data
    review = data.loc[flagged, ["height", "weight"]].copy()
    review["bmi"]         = bmi_tmp.loc[flagged].round(1)
    review["swapped_bmi"] = swapped_bmi.loc[flagged].round(1)
    review["pattern"] = np.select(
        [copy_err.loc[flagged], swap_candidate.loc[flagged], tiny_h_only.loc[flagged]],
        ["copy_error (h≈w)", "possible_swap (tiny h)", "tiny_height_error"],
        default="ambiguous_impossible_bmi",
    )
    preserved_high = has_both & ~flagged & bmi_tmp.between(HIGH_BMI_FLOOR, BMI_MAX, inclusive="right")
    counts = {"flagged": int(flagged.sum()), "copy_err": int(copy_err.sum()), "swap": int(swap_candidate.sum()),
              "tiny_h": int(tiny_h_only.sum()), "other": int(other_bad.sum()),
              "preserved_high": int(preserved_high.sum())}

    # 4. Apply pattern-specific fixes (each one logged)
    before_h, before_w = data["height"].copy(), data["weight"].copy()
    data.loc[copy_err, "weight"] = np.nan
    if AUTO_SWAP_HEIGHT_WEIGHT:
        data.loc[swap_candidate, ["height", "weight"]] = data.loc[swap_candidate, ["weight", "height"]].to_numpy()
    else:
        data.loc[swap_candidate, ["height", "weight"]] = np.nan
    data.loc[tiny_h_only, "height"] = np.nan
    data.loc[other_bad, ["height", "weight"]] = np.nan

    if logger is not None:
        swap_action = "values exchanged" if AUTO_SWAP_HEIGHT_WEIGHT else "-> NaN"
        logger.record(step, "copy error (height typed into weight)", "weight", copy_err, before_w, data["weight"],
                      "-> NaN", "weight equal to height (e.g. 164 cm and 164 kg) is a copy error; height is kept")
        for c, before in [("height", before_h), ("weight", before_w)]:
            logger.record(step, "possible height/weight swap", c, swap_candidate, before, data[c], swap_action,
                          "tiny height with heavy weight; swapping would look realistic but is not certain")
        logger.record(step, "tiny height", "height", tiny_h_only, before_h, data["height"], "-> NaN",
                      f"height < {TINY_HEIGHT_CUTOFF} cm with an impossible BMI")
        for c, before in [("height", before_h), ("weight", before_w)]:
            logger.record(step, "impossible BMI, cause unclear", c, other_bad, before, data[c], "-> NaN",
                          f"BMI outside [{BMI_MIN}, {BMI_MAX}] and no pattern explains it")
    return data, review, counts


def clean_records(records: pd.DataFrame, logger=None, verbose: bool = False) -> pd.DataFrame:
    """Apply every cleaning rule of Cells 9, 10, 11 and 12, in the same order, to raw records.

    Works on the raw training rows and on new patient records (which have no `id` or `cardio`).
    Impossible or unfixable values become NaN; nothing is invented. Missing values stay NaN:
    they are filled later by the imputer inside the model pipeline, which learns from training data only.
    """
    out = standardize_formats(records, logger=logger, verbose=verbose)
    out = convert_age_to_years(out, logger=logger, verbose=verbose)
    out, _ = clean_body_and_bp(out, logger=logger, verbose=verbose)
    out, _, _ = check_bmi_consistency(out, logger=logger, verbose=verbose)
    return out


NUM_IMPUTE = ["height", "weight", "ap_hi", "ap_lo", "age_years"]


CAT_IMPUTE = ["cholesterol", "gluc", "smoke", "alco", "active"]


class StochasticHGBImputer(BaseEstimator, TransformerMixin):
    """
    Leak-free stochastic imputer using HistGradientBoosting.
    - Handles both numeric-coded (0/1, 1/2/3) and string-labeled ('Y'/'N') categoricals.
    - Fits strictly on training data (pass train_raw only).
    - Adds out-of-sample residual noise for numerics (preserves variance).
    - Samples from predicted class probabilities for categoricals (preserves class mix).
    The original author's imputer, unchanged. It now sits inside the model Pipeline, so it is refitted
    on the training part of every CV fold. With stochastic=False it is a deterministic model-based imputer.
    """

    def __init__(
        self,
        num_cols,
        cat_cols,
        feature_cols,
        max_iter=100,
        only_if_missing=True,
        stochastic=True,
        random_state=42,
    ):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.feature_cols = feature_cols
        self.max_iter = max_iter
        self.only_if_missing = only_if_missing
        self.stochastic = stochastic
        self.random_state = random_state

    def _align_categories(self, X_df):
        X_df = X_df.copy()
        for c, cats in self.cat_dtypes_.items():
            X_df[c] = pd.Categorical(X_df[c], categories=cats)
        return X_df

    def fit(self, X, y=None):
        X_raw = X[self.feature_cols].copy()
        self.cat_dtypes_ = {}
        self.int_cat_cols_ = set()

        for c in self.feature_cols:
            if (
                pd.api.types.is_object_dtype(X_raw[c])
                or pd.api.types.is_string_dtype(X_raw[c])
                or isinstance(X_raw[c].dtype, pd.CategoricalDtype)
            ):
                cat_series = X_raw[c].astype("category")
                self.cat_dtypes_[c] = cat_series.cat.categories
                X_raw[c] = cat_series
            elif c in self.cat_cols and pd.api.types.is_numeric_dtype(X_raw[c]):
                self.int_cat_cols_.add(c)

        self.models_ = {}
        self.residuals_ = {}
        self.bounds_ = {}
        self.fallbacks_ = {}

        # Honest fallbacks computed strictly from observed training values
        for c in self.num_cols:
            obs = X_raw[c].dropna()
            self.fallbacks_[c] = float(obs.median())
            self.bounds_[c] = (float(obs.min()), float(obs.max()))
        for c in self.cat_cols:
            obs = X_raw[c].dropna()
            mode_val = obs.mode().iloc[0]
            self.fallbacks_[c] = int(mode_val) if c in self.int_cat_cols_ else mode_val
        for c in self.feature_cols:
            if c not in self.fallbacks_:
                self.fallbacks_[c] = X_raw[c].dropna().mode().iloc[0]

        for idx, c in enumerate(list(self.num_cols) + list(self.cat_cols)):
            if self.only_if_missing and not X_raw[c].isna().any():
                continue

            pred_cols = [f for f in self.feature_cols if f != c]
            obs_df = X_raw[X_raw[c].notna()]
            X_obs = obs_df[pred_cols]

            if c in self.num_cols:
                y_obs = obs_df[c].astype(float)

                # Out-of-sample residuals for realistic stochastic noise
                if self.stochastic and len(obs_df) >= 50:
                    X_tr, X_val, y_tr, y_val = train_test_split(
                        X_obs, y_obs, test_size=0.2, random_state=self.random_state + idx
                    )
                    val_model = HistGradientBoostingRegressor(
                        max_iter=self.max_iter,
                        categorical_features="from_dtype",
                        random_state=self.random_state + idx,
                    ).fit(X_tr, y_tr)
                    self.residuals_[c] = y_val.to_numpy() - val_model.predict(X_val)
                else:
                    self.residuals_[c] = np.array([0.0])

                model = HistGradientBoostingRegressor(
                    max_iter=self.max_iter,
                    categorical_features="from_dtype",
                    random_state=self.random_state + idx,
                ).fit(X_obs, y_obs)
            else:
                y_obs = (
                    obs_df[c].astype(int)
                    if c in self.int_cat_cols_
                    else obs_df[c].to_numpy()
                )
                model = HistGradientBoostingClassifier(
                    max_iter=self.max_iter,
                    categorical_features="from_dtype",
                    random_state=self.random_state + idx,
                ).fit(X_obs, y_obs)

            self.models_[c] = (model, pred_cols)

        return self

    def transform(self, X):
        X_in = self._align_categories(X[self.feature_cols])
        X_out = X.copy()
        for c, cats in self.cat_dtypes_.items():
            X_out[c] = pd.Categorical(X_out[c], categories=cats)

        rng = np.random.default_rng(self.random_state)

        for c in list(self.num_cols) + list(self.cat_cols):
            missing_mask = X_in[c].isna()
            n_miss = int(missing_mask.sum())
            if n_miss == 0:
                continue

            if c in self.models_:
                model, pred_cols = self.models_[c]
                X_miss = X_in.loc[missing_mask, pred_cols]

                if c in self.num_cols:
                    preds = model.predict(X_miss)
                    if self.stochastic:
                        noise = rng.choice(self.residuals_[c], size=n_miss, replace=True)
                        lo, hi = self.bounds_[c]
                        preds = np.clip(preds + noise, lo, hi)
                    X_out.loc[missing_mask, c] = preds
                else:
                    if self.stochastic:
                        proba = model.predict_proba(X_miss)
                        cdf = np.cumsum(proba, axis=1)
                        cdf[:, -1] = 1.0
                        draws = (rng.random(n_miss)[:, None] > cdf).sum(axis=1)
                        X_out.loc[missing_mask, c] = model.classes_[draws]
                    else:
                        X_out.loc[missing_mask, c] = model.predict(X_miss)
            else:
                X_out.loc[missing_mask, c] = self.fallbacks_[c]

        # Catch any missing values in non-modeled feature columns (e.g., gender at test time)
        for c in self.feature_cols:
            if X_out[c].isna().any():
                X_out[c] = X_out[c].fillna(self.fallbacks_[c])

        # Cast only integer-coded categoricals back to clean int
        for c in self.int_cat_cols_:
            if X_out[c].notna().all():
                X_out[c] = X_out[c].astype(int)

        return X_out


ENGINEERED = ("bmi", "pulse_pressure", "map", "bp_stage", "hypertension", "bmi_category", "age_x_bp")


ORIGINAL_EXTRA = ("bmi", "pulse_pressure")   # the derived features of the original notebook


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add engineered features computed row by row from the (imputed) measurements.

    Nothing is learned in fit() and the target is never used, so this step cannot leak.
    `extra` lists names from ENGINEERED. A missing input gives a missing feature (NaN).
    """

    def __init__(self, extra=()):
        self.extra = extra

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)   # only the column names are stored
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        out = X.copy()
        hi, lo = out["ap_hi"], out["ap_lo"]
        both_bp = (hi.notna() & lo.notna()).to_numpy()
        bmi = out["weight"] / (out["height"] / 100) ** 2
        if "bmi" in self.extra:
            out["bmi"] = bmi
        if "pulse_pressure" in self.extra:
            out["pulse_pressure"] = hi - lo
        if "map" in self.extra:                      # mean arterial pressure
            out["map"] = (hi + 2 * lo) / 3
        if "bp_stage" in self.extra:                 # ACC/AHA 2017: 0 normal, 1 elevated, 2 stage 1, 3 stage 2
            stage = np.select([(hi >= 140) | (lo >= 90), (hi >= 130) | (lo >= 80), hi >= 120], [3, 2, 1], default=0)
            out["bp_stage"] = np.where(both_bp, stage, np.nan)
        if "hypertension" in self.extra:             # 1 = blood pressure at or above 140/90
            out["hypertension"] = np.where(both_bp, ((hi >= 140) | (lo >= 90)).astype(float), np.nan)
        if "bmi_category" in self.extra:             # WHO: 0 under, 1 normal, 2 over, 3-5 obesity classes I-III
            out["bmi_category"] = pd.cut(bmi, [0, 18.5, 25, 30, 35, 40, np.inf], labels=False, right=False).astype(float)
        if "age_x_bp" in self.extra:                 # interaction: age (years) x systolic BP / 100
            out["age_x_bp"] = out["age_years"] * hi / 100
        return out


def predict_cardio_risk(patient: dict, bundle: dict) -> dict:
    """Estimate the cardiovascular-disease risk score of ONE patient. Screening aid only, NOT a diagnosis.

    `patient` holds the 11 measurements; age may be given as `age_years` or as `age` (days or years), and text
    such as "Male", "170 cm" or "120/80" is accepted. The record is cleaned by clean_records(), with exactly the
    training rules: clear typos are fixed and impossible values become missing. Missing values are then handled
    by the saved pipeline exactly as in training (its imputer was fitted on training data only). Every such
    change is listed in `notes`, as is any value outside the range seen in training. Age and gender are required.
    """
    cleaned = clean_records(pd.DataFrame([patient]))
    for c in bundle["input_features"]:
        if c not in cleaned.columns:
            cleaned[c] = np.nan
    cleaned = cleaned[bundle["input_features"]].astype("float64")
    row = cleaned.iloc[0]
    if pd.isna(row["gender"]) or pd.isna(row["age_years"]):
        raise ValueError("A valid age and gender are required.")
    if isinstance(bundle["imputation"], dict):
        handled = "handled by each ensemble member: " + "; ".join(
            f"{name}: {strategy}" for name, strategy in bundle["imputation"].items())
    elif bundle["imputation"].startswith("native"):
        handled = "the model handles the missing value itself (as in training)"
    else:
        handled = f"filled by the pipeline's imputer ({bundle['imputation']}, fitted on training data only)"

    notes = []
    for c in bundle["input_features"]:
        given = patient.get(c, patient.get("age")) if c == "age_years" else patient.get(c)
        value = row[c]
        if given is None or (isinstance(given, float) and np.isnan(given)):
            notes.append(f"{c}: not given -> {handled}")
        elif pd.isna(value):
            notes.append(f"{c}: {given!r} is impossible or unreadable -> treated as missing; {handled}")
        else:
            try:
                changed = float(given) != float(value)
            except (TypeError, ValueError):
                changed = False                   # text such as 'Male' or '170 cm' was converted to a code/number
            if changed:
                notes.append(f"{c}: {given!r} read as {value:g} (cleaning rule)")
        low_high = bundle["training_ranges"].get(c)
        if low_high and pd.notna(value) and not (low_high[0] <= value <= low_high[1]):
            notes.append(f"{c} = {value:g} is outside the training range {low_high}: the estimate is less reliable")

    score = float(bundle["pipeline"].predict_proba(cleaned)[:, 1][0])
    return {
        "risk_score": round(score, 4),
        "risk_score_pct": f"{score:.1%}",
        "threshold_used": bundle["threshold"],
        "elevated_risk_screening": bool(score >= bundle["threshold"]),
        "notes": notes,
        "disclaimer": bundle["disclaimer"],
    }


def load_bundle(path):
    """Load a saved bundle and warn about different library versions."""
    bundle = joblib.load(path)
    for package, saved in bundle["library_versions"].items():
        if package == "python":
            installed = f"{sys.version_info.major}.{sys.version_info.minor}"
            expected = ".".join(saved.split(".")[:2])
        else:
            expected = saved
            try:
                installed = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                installed = "not installed"
        if installed != expected:
            print(f"WARNING: {package}: bundle expects {expected}, installed {installed}")
    return bundle

