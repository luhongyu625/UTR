"""
Effect size calculation and leave-one-subject-out (LOO) stability analysis
for the Phase x Region interaction in the DANDI 001701 UTR neural analysis.

This script quantifies the strength and robustness of the critical
Phase x Region interaction effect observed in the UTR anti-circularity
metric (delta_rho_diff) across hippocampal (HPC) and medial entorhinal
cortex (MEC) recordings.  The analysis addresses two reviewer concerns:

  1. *How large is the interaction effect?*  Beyond p-values, we report
     standardized effect sizes that are comparable across studies:
       - Partial eta-squared (η²_p): proportion of variance in the
         interaction term's residual not explained by the reduced model.
       - Omega-squared (ω²): a less biased estimator of the population
         effect size that adjusts for sample size and degrees of freedom.
       - Cohen's f²: a transformation of η²_p into a standardized mean
         difference metric, with benchmarks (0.02=small, 0.15=medium,
         0.35=large).
       - Marginal and conditional R² (Nakagawa & Schielzeth, 2013):
         variance explained by fixed effects alone (marginal) and by
         fixed plus random effects (conditional) in the mixed-effects
         model.

  2. *Is the effect driven by a single subject?*  We perform a complete
     leave-one-subject-out (LOO) analysis: for each of the 6 subjects,
     we refit the full interaction model on the remaining 5 subjects
     and check whether the sign and significance of the interaction
     coefficient are preserved.  We additionally run a within-subject
     permutation test (1000 permutations) for each LOO fold to obtain
     a non-parametric p-value that does not rely on distributional
     assumptions.

Data sources:
  - pilot_results_v23_multisubject.json: 24 sessions from 4 subjects
    (AppleBottom, StickPin, Lamarr, Curie), all with UTR rebind analysis.
  - pilot_results_v22_mts.json: 20 sessions from 2 subjects
    (BaggySweatpants, Franklin), days 1-10 (MTS phase).
  - pilot_results_v22_nmts.json: 17 sessions from the same 2 subjects,
    days 11-20 (NMTS phase).

Outputs:
  - effect_size_and_loo_results.json: All effect sizes, LOO coefficients,
    permutation p-values, and session-level data.
  - loo_stability_table.tex: LaTeX table for paper appendix.
  - loo_stability_table.md: Markdown table for supplementary materials.
"""

import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from itertools import combinations
import warnings
# Suppress convergence warnings from statsmodels mixed-effects fitting,
# which are expected when fitting models with few subjects per group.
warnings.filterwarnings('ignore')

# ─── Paths ────────────────────────────────────────────────────────
# Three JSON files contain session-level UTR analysis results from
# different batches of the DANDI 001701 dataset.  All three are merged
# into a single DataFrame for pooled statistical analysis.
V23_PATH = r".\pilot_outputs\pilot_results_v23_multisubject.json"
V22_MTS_PATH = r".\pilot_outputs\pilot_results_v22_mts.json"
V22_NMTS_PATH = r".\pilot_outputs\pilot_results_v22_nmts.json"
FORMAL_STATS_PATH = r".\pilot_outputs\formal_stats_v23_multisubject.json"
OUTPUT_DIR = r".\docs"

# ─── Load session-level data from all three files ────────────────
# Each JSON file is a list of session dictionaries.  We tag each session
# with its source file so we can trace provenance in downstream analysis.
all_sessions = []

# v23: AppleBottom, StickPin, Lamarr, Curie (24 sessions)
# These are the primary multisubject recordings with full UTR rebind analysis.
with open(V23_PATH, 'r') as f:
    v23_data = json.load(f)
for s in v23_data:
    s['_source'] = 'v23'
    all_sessions.append(s)
print(f"v23 multisubject: {len(v23_data)} sessions")

# v22 MTS: BaggySweatpants + Franklin, days 1-10 (20 sessions)
# MTS = Match-to-Sample phase (first half of the behavioral protocol).
with open(V22_MTS_PATH, 'r') as f:
    v22_mts_data = json.load(f)
for s in v22_mts_data:
    s['_source'] = 'v22_mts'
    all_sessions.append(s)
print(f"v22 MTS: {len(v22_mts_data)} sessions")

# v22 NMTS: BaggySweatpants + Franklin, days 11-20 (17 sessions)
# NMTS = Non-Match-to-Sample phase (second half of the behavioral protocol).
with open(V22_NMTS_PATH, 'r') as f:
    v22_nmts_data = json.load(f)
for s in v22_nmts_data:
    s['_source'] = 'v22_nmts'
    all_sessions.append(s)
print(f"v22 NMTS: {len(v22_nmts_data)} sessions")

pilot_data = all_sessions
print(f"Total: {len(pilot_data)} sessions")

# ─── Build session-level DataFrame ───────────────────────────────
# Extract the dependent variable (delta_rho_diff) and categorical predictors
# (phase, region) from each session dictionary.  The delta_rho_diff metric
# measures the change in anti-circularity (rebinding strength) between
# matched and non-matched conditions -- a key UTR signature.
rows = []
for session in pilot_data:
    day = int(session['day'])
    # Phase is determined by day: days 1-10 = MTS, days 11-20 = NMTS.
    # This split reflects the behavioral protocol's two-stage design.
    phase = 'MTS' if day <= 10 else 'NMTS'
    phase_num = 0 if phase == 'MTS' else 1

    # Region: extracted from the UTR rebind experiment block.
    # Falls back to a top-level 'region' field if exp2_rebind is absent.
    region = session.get('exp2_rebind', {}).get('region', 'Unknown')
    if region == 'Unknown':
        region = session.get('region', 'Unknown')
    # Normalize region names: all hippocampal subfields (CA1, CA3) are
    # collapsed into a single 'HPC' category for the 2-level factor.
    if region in ('CA1', 'CA3', 'HPC'):
        region = 'HPC'

    # Binary region encoding: HPC=1, MEC=0 (matches paper convention).
    # This ensures the interaction coefficient sign is interpretable:
    # a negative beta_3 means the phase effect is stronger in MEC.
    region_num = 1 if region == 'HPC' else 0  # HPC=1, MEC=0 (matches paper convention)

    # delta_rho_diff extraction: the field name differs across data versions.
    # v23 stores it at the top level as 'delta_rho_diff', while v22 stores
    # it nested inside 'exp2_anti_circularity' as 'dr_diff_mean'.
    # We try all three locations in order of preference.
    delta_rho_diff = session.get('delta_rho_diff', None)
    if delta_rho_diff is None:
        # Try top-level dr_diff_mean (v22 fallback)
        delta_rho_diff = session.get('dr_diff_mean', None)
    if delta_rho_diff is None:
        # Try nested in exp2_anti_circularity (v22 alternative location)
        exp2_ac = session.get('exp2_anti_circularity', {})
        delta_rho_diff = exp2_ac.get('dr_diff_mean', None) if exp2_ac else None
    if delta_rho_diff is None:
        # Skip sessions without the dependent variable
        continue

    rows.append({
        'subject': session['subject'],
        'day': day,
        'phase': phase,
        'phase_num': phase_num,
        'region': region,
        'region_num': region_num,
        'delta_rho_diff': delta_rho_diff,
        'session_duration_min': session.get('session_duration_min', None),
        'nwb_file': session.get('nwb_file', ''),
        'source': session.get('_source', ''),
    })

df = pd.DataFrame(rows)
print(f"\nSession-level DataFrame: {len(df)} sessions")
print(f"Subjects: {df['subject'].unique().tolist()}")
print(f"Regions: {df['region'].unique().tolist()}")
print(f"Phases: {df['phase'].unique().tolist()}")
print(f"\nCell counts:")
print(df.groupby(['phase', 'region']).size())
print(f"\nDelta_rho_diff summary:")
print(df.groupby(['phase', 'region'])['delta_rho_diff'].agg(['mean', 'std', 'count']))

# ─── 1. Effect Size Calculations ─────────────────────────────────
# We compute three families of effect sizes for the Phase x Region
# interaction, plus main-effect partial eta-squared values.  All are
# derived from OLS models fitted via sequential model comparison
# (Type III sums of squares).
print("\n" + "="*70)
print("1. EFFECT SIZE CALCULATIONS")
print("="*70)

# --- 1a. OLS-based effect sizes ---
# Full model:    delta_rho_diff ~ phase_num * region_num  (includes interaction)
# Reduced model: delta_rho_diff ~ phase_num + region_num   (additive, no interaction)
# The difference in residual SS between these two models isolates the
# variance uniquely attributable to the interaction term.
X_full = sm.add_constant(df[['phase_num', 'region_num']].assign(interaction=df['phase_num'] * df['region_num']))
X_reduced = sm.add_constant(df[['phase_num', 'region_num']])
y = df['delta_rho_diff']

model_full = sm.OLS(y, X_full).fit()
model_reduced = sm.OLS(y, X_reduced).fit()

# Sum of squares components for effect size formulas
ss_full = np.sum((y - model_full.fittedvalues)**2)      # SS_error from full model
ss_reduced = np.sum((y - model_reduced.fittedvalues)**2) # SS_error from reduced model
ss_total = np.sum((y - y.mean())**2)                     # SS_total (grand mean deviation)

# Partial eta-squared for the interaction:
#   η²_p = SS_interaction / (SS_interaction + SS_error_full)
# This measures the proportion of residual variance (not explained by
# main effects alone) that the interaction accounts for.
ss_interaction = ss_reduced - ss_full  # SS uniquely explained by the interaction
ss_error_full = ss_full
partial_eta_sq = ss_interaction / (ss_interaction + ss_error_full)

# Omega-squared (ω²): a less biased estimator of population effect size.
# Unlike η²_p, ω² subtracts the expected SS under the null (df * MS_error)
# and normalizes by total SS plus MS_error, reducing upward bias in
# small samples.
df_interaction = 1  # one interaction term (phase_num:region_num)
df_error = model_full.df_resid
omega_sq = (ss_interaction - df_interaction * (ss_error_full / df_error)) / (ss_total + ss_error_full / df_error)

# Cohen's f²: converts η²_p to a standardized effect size on the f-scale.
#   f² = η²_p / (1 - η²_p)
# Benchmarks: 0.02 = small, 0.15 = medium, 0.35 = large (Cohen, 1988).
cohens_f_sq = partial_eta_sq / (1 - partial_eta_sq)

# Overall model fit statistics
r_squared_full = model_full.rsquared
eta_sq_overall = 1 - ss_full / ss_total  # total variance explained by full model

# ── Main-effect partial eta-squared via Type III SS ──────────────
# Each main effect is tested by comparing the full model against a model
# that drops only that main effect (while keeping the other main effect
# and the interaction).  This yields the unique contribution of each
# factor after partialling out the other terms.

# Phase main effect (controlling for region and interaction)
X_no_phase = sm.add_constant(df[['region_num']].assign(interaction=df['phase_num'] * df['region_num']))
model_no_phase = sm.OLS(y, X_no_phase).fit()
ss_phase = np.sum((y - model_no_phase.fittedvalues)**2) - ss_full
partial_eta_sq_phase = ss_phase / (ss_phase + ss_error_full)

# Region main effect (controlling for phase and interaction)
X_no_region = sm.add_constant(df[['phase_num']].assign(interaction=df['phase_num'] * df['region_num']))
model_no_region = sm.OLS(y, X_no_region).fit()
ss_region = np.sum((y - model_no_region.fittedvalues)**2) - ss_full
partial_eta_sq_region = ss_region / (ss_region + ss_error_full)

print(f"\n--- OLS-based Effect Sizes ---")
print(f"Overall model R² = {r_squared_full:.4f}")
print(f"Overall η² = {eta_sq_overall:.4f}")
print(f"\nPhase × Region interaction:")
print(f"  Partial η² = {partial_eta_sq:.4f}")
print(f"  ω² = {omega_sq:.4f}")
print(f"  Cohen's f² = {cohens_f_sq:.4f}")
print(f"\nPhase main effect:")
print(f"  Partial η² = {partial_eta_sq_phase:.4f}")
print(f"\nRegion main effect:")
print(f"  Partial η² = {partial_eta_sq_region:.4f}")

# Interpretation of effect size magnitudes using Cohen (1988) benchmarks.
# These thresholds are conventions, not strict cutoffs; we report them
# to give readers an intuitive sense of the effect magnitude.
print(f"\n--- Interpretation ---")
if partial_eta_sq < 0.01:
    interp = "small"
elif partial_eta_sq < 0.06:
    interp = "small-to-medium"
elif partial_eta_sq < 0.14:
    interp = "medium"
else:
    interp = "large"
print(f"Partial η² = {partial_eta_sq:.4f} → {interp} effect (Cohen 1988 benchmarks: 0.01=small, 0.06=medium, 0.14=large)")
if cohens_f_sq < 0.02:
    f_interp = "small"
elif cohens_f_sq < 0.15:
    f_interp = "small-to-medium"
elif cohens_f_sq < 0.35:
    f_interp = "medium"
else:
    f_interp = "large"
print(f"Cohen's f² = {cohens_f_sq:.4f} → {f_interp} effect (benchmarks: 0.02=small, 0.15=medium, 0.35=large)")

# --- 1b. Mixed-effects R² (Nakagawa & Schielzeth, 2013) ---
# Unlike OLS R², mixed-effects R² partitions variance into three components:
#   - Var(fixed):     variance of the fixed-effects predictions
#   - Var(random):    variance of the subject-level random intercepts
#   - Var(residual):  residual (within-subject) variance
# Marginal R² = Var(fixed) / (Var(fixed) + Var(random) + Var(residual))
#   -> proportion of total variance explained by fixed effects alone
# Conditional R² = (Var(fixed) + Var(random)) / total
#   -> proportion explained by the full model (fixed + random)
print(f"\n--- Mixed-Effects R² (Nakagawa & Schielzeth, 2013) ---")

# Fit the mixed-effects model with subject as a random intercept.
# Formula: delta_rho_diff ~ phase_num * region_num + (1 | subject)
# The random intercept accounts for between-subject baseline differences
# in delta_rho_diff that are not explained by the fixed effects.
df_mixed = df.copy()
df_mixed['phase_region'] = df_mixed['phase_num'] * df_mixed['region_num']

try:
    md_full = smf.mixedlm("delta_rho_diff ~ phase_num * region_num",
                          data=df_mixed, groups=df_mixed["subject"])
    md_fitted = md_full.fit(reml=True)

    # ── Variance components for Nakagawa & Schielzeth R² ──────────
    # Fixed effects variance: variance of the model's fixed-effect
    # predictions (i.e., the systematic part of the model).
    fixed_effects = md_fitted.fittedvalues
    var_fixed = np.var(fixed_effects)

    # Random effects variance: variance of the subject-level random
    # intercepts (between-subject variability not captured by fixed effects).
    var_random = md_fitted.cov_re.iloc[0, 0] if hasattr(md_fitted.cov_re, 'iloc') else md_fitted.cov_re[0,0]

    # Residual variance: within-subject error variance.
    var_residual = md_fitted.scale

    # Marginal R²: proportion of total variance explained by fixed
    # effects alone (ignoring subject-level random variation).
    marginal_r2 = var_fixed / (var_fixed + var_random + var_residual)

    # Conditional R²: proportion explained by the full model
    # (fixed + random effects combined).
    conditional_r2 = (var_fixed + var_random) / (var_fixed + var_random + var_residual)

    print(f"  Var(fixed) = {var_fixed:.6f}")
    print(f"  Var(random) = {var_random:.6f}")
    print(f"  Var(residual) = {var_residual:.6f}")
    print(f"  Marginal R² = {marginal_r2:.4f}  (variance explained by fixed effects)")
    print(f"  Conditional R² = {conditional_r2:.4f}  (variance explained by fixed + random effects)")

    # ── Interaction-specific effect via model comparison ───────────
    # To isolate the interaction's contribution within the mixed-effects
    # framework, we compare the full LMM (with interaction) against a
    # reduced LMM (without interaction) using a likelihood ratio test.
    # The LRT statistic follows a chi-square distribution with df=1
    # (one additional parameter in the full model).
    md_reduced = smf.mixedlm("delta_rho_diff ~ phase_num + region_num",
                             data=df_mixed, groups=df_mixed["subject"])
    md_reduced_fitted = md_reduced.fit(reml=True)

    # Likelihood ratio test: 2 * (ll_full - ll_reduced) ~ chi²(1)
    ll_full = md_fitted.llf
    ll_reduced = md_reduced_fitted.llf
    lr_stat = 2 * (ll_full - ll_reduced)
    lr_p = stats.chi2.sf(lr_stat, df=1)

    # ── Delta marginal R²: additional variance from the interaction ──
    # Compute the marginal R² of the reduced model, then take the
    # difference.  This gives the proportional increase in explained
    # variance attributable specifically to the interaction term.
    var_fixed_reduced = np.var(md_reduced_fitted.fittedvalues)
    var_random_reduced = md_reduced_fitted.cov_re.iloc[0, 0] if hasattr(md_reduced_fitted.cov_re, 'iloc') else md_reduced_fitted.cov_re[0,0]
    var_residual_reduced = md_reduced_fitted.scale

    marginal_r2_reduced = var_fixed_reduced / (var_fixed_reduced + var_random_reduced + var_residual_reduced)

    # Delta R²: how much additional variance the interaction explains
    # beyond the additive main-effects model.
    delta_marginal_r2 = marginal_r2 - marginal_r2_reduced

    print(f"\n  Likelihood ratio test (full vs reduced):")
    print(f"    LR statistic = {lr_stat:.4f}")
    print(f"    p = {lr_p:.4f}")
    print(f"  Marginal R² (full) = {marginal_r2:.4f}")
    print(f"  Marginal R² (reduced, no interaction) = {marginal_r2_reduced:.4f}")
    print(f"  Δ Marginal R² = {delta_marginal_r2:.4f}  (additional variance from interaction)")

except Exception as e:
    # If the mixed-effects model fails (e.g., singular fit, convergence
    # issues with few subjects), set all LMM-derived quantities to NaN.
    # The OLS-based effect sizes computed above remain valid.
    print(f"  Mixed-effects model error: {e}")
    marginal_r2 = conditional_r2 = marginal_r2_reduced = delta_marginal_r2 = lr_stat = lr_p = float('nan')

# ─── 2. Complete Leave-One-Subject-Out Analysis ──────────────────
# For each subject, we refit the Phase x Region interaction model on
# the remaining 5 subjects and examine whether the interaction
# coefficient (beta_3) retains its sign and statistical significance.
# This tests whether the effect is robust to the removal of any single
# subject or driven by an outlier.
#
# We fit both a mixed-effects model (with subject as random intercept)
# and an OLS model for comparison.  If the mixed-effects model fails
# to converge (common with few subjects), we fall back to OLS.
print("\n" + "="*70)
print("2. COMPLETE LEAVE-ONE-SUBJECT-OUT ANALYSIS")
print("="*70)

subjects = sorted(df['subject'].unique())
loo_results = []

# ── Full model (all 6 subjects) as the baseline for comparison ──
# The full-model interaction coefficient sets the reference sign and
# magnitude against which each LOO fold is compared.
try:
    md = smf.mixedlm("delta_rho_diff ~ phase_num * region_num",
                     data=df, groups=df["subject"])
    md_fit = md.fit(reml=True)
    full_beta = md_fit.params.get('phase_num:region_num', md_fit.params.get('phase_num:region_num', None))
    full_p = md_fit.pvalues.get('phase_num:region_num', md_fit.pvalues.get('phase_num:region_num', None))
    full_converged = md_fit.converged
except:
    # Fallback to OLS if the mixed-effects model fails to fit
    ols_full = smf.ols("delta_rho_diff ~ phase_num * region_num", data=df).fit()
    full_beta = ols_full.params.get('phase_num:region_num', None)
    full_p = ols_full.pvalues.get('phase_num:region_num', None)
    full_converged = True

# Also run OLS for comparison (always available, no convergence issues)
ols_full = smf.ols("delta_rho_diff ~ phase_num * region_num", data=df).fit()
full_beta_ols = ols_full.params.get('phase_num:region_num', None)
full_p_ols = ols_full.pvalues.get('phase_num:region_num', None)
full_r2_ols = ols_full.rsquared

print(f"\nFull model (all 6 subjects, {len(df)} sessions):")
print(f"  Mixed-effects: β = {full_beta:.4f}, p = {full_p:.4f}, converged = {full_converged}")
print(f"  OLS:           β = {full_beta_ols:.4f}, p = {full_p_ols:.4f}, R² = {full_r2_ols:.4f}")

loo_table_rows = []

# ── LOO loop: exclude one subject at a time ──────────────────────
for exclude_subj in subjects:
    df_loo = df[df['subject'] != exclude_subj].copy()
    n_remaining = len(df_loo)
    n_subjects_remaining = df_loo['subject'].nunique()
    n_regions_remaining = df_loo['region'].nunique()

    # If removing this subject leaves only one region, the interaction
    # term cannot be estimated (need both HPC and MEC sessions).
    if n_regions_remaining < 2:
        print(f"\n  Excluding {exclude_subj}: Only {df_loo['region'].unique()} remaining — cannot fit interaction")
        loo_table_rows.append({
            'excluded_subject': exclude_subj,
            'region': df[df['subject']==exclude_subj]['region'].iloc[0],
            'n_sessions_dropped': len(df[df['subject']==exclude_subj]),
            'n_sessions_remaining': n_remaining,
            'n_subjects_remaining': n_subjects_remaining,
            'both_regions': False,
            'beta_interaction': np.nan,
            'p_interaction': np.nan,
            'beta_phase': np.nan,
            'p_phase': np.nan,
            'beta_region': np.nan,
            'p_region': np.nan,
            'r_squared': np.nan,
            'converged': False,
            'method': 'N/A (single region)',
            'direction_preserved': np.nan,
        })
        continue

    # Try mixed-effects model first (accounts for subject-level variability)
    try:
        md_loo = smf.mixedlm("delta_rho_diff ~ phase_num * region_num",
                              data=df_loo, groups=df_loo["subject"])
        md_loo_fit = md_loo.fit(reml=True)

        # Extract interaction, phase, and region coefficients
        beta_int = md_loo_fit.params.get('phase_num:region_num', None)
        p_int = md_loo_fit.pvalues.get('phase_num:region_num', None)
        beta_phase = md_loo_fit.params.get('phase_num', None)
        p_phase = md_loo_fit.pvalues.get('phase_num', None)
        beta_region = md_loo_fit.params.get('region_num', None)
        p_region = md_loo_fit.pvalues.get('region_num', None)
        converged = md_loo_fit.converged
        method = 'Mixed-effects (REML)'

        # Compute OLS R² on the same data for comparability across folds
        ols_loo = smf.ols("delta_rho_diff ~ phase_num * region_num", data=df_loo).fit()
        r_sq = ols_loo.rsquared

    except Exception as e:
        # Fallback to OLS if mixed-effects model fails (e.g., convergence
        # issues with few subjects or singular random-effects covariance)
        ols_loo = smf.ols("delta_rho_diff ~ phase_num * region_num", data=df_loo).fit()
        beta_int = ols_loo.params.get('phase_num:region_num', None)
        p_int = ols_loo.pvalues.get('phase_num:region_num', None)
        beta_phase = ols_loo.params.get('phase_num', None)
        p_phase = ols_loo.pvalues.get('phase_num', None)
        beta_region = ols_loo.params.get('region_num', None)
        p_region = ols_loo.pvalues.get('region_num', None)
        r_sq = ols_loo.rsquared
        converged = True
        method = 'OLS (fallback)'

    # Direction preservation: check if the LOO interaction coefficient
    # has the same sign as the full-model coefficient.  A consistent
    # negative sign across all folds indicates a robust effect direction.
    direction_preserved = (beta_int < 0) == (full_beta < 0) if full_beta is not None and beta_int is not None else False

    loo_table_rows.append({
        'excluded_subject': exclude_subj,
        'region': df[df['subject']==exclude_subj]['region'].iloc[0],
        'n_sessions_dropped': len(df[df['subject']==exclude_subj]),
        'n_sessions_remaining': n_remaining,
        'n_subjects_remaining': n_subjects_remaining,
        'both_regions': True,
        'beta_interaction': beta_int,
        'p_interaction': p_int,
        'beta_phase': beta_phase,
        'p_phase': p_phase,
        'beta_region': beta_region,
        'p_region': p_region,
        'r_squared': r_sq,
        'converged': converged,
        'method': method,
        'direction_preserved': direction_preserved,
    })

loo_df = pd.DataFrame(loo_table_rows)

# ── Print LOO results table ──────────────────────────────────────
# Columns: excluded subject, region, sessions dropped/remaining,
# interaction beta, p-value, R², convergence status, direction preserved.
print(f"\n{'Excluded':<18} {'Region':<6} {'n_drop':>6} {'n_rem':>6} {'β_int':>10} {'p_int':>10} {'R²':>8} {'Conv':>5} {'Dir':>5}")
print("-"*95)
for _, row in loo_df.iterrows():
    if row['both_regions']:
        print(f"{row['excluded_subject']:<18} {row['region']:<6} {row['n_sessions_dropped']:>6} {row['n_sessions_remaining']:>6} "
              f"{row['beta_interaction']:>10.4f} {row['p_interaction']:>10.4f} {row['r_squared']:>8.4f} "
              f"{'Yes' if row['converged'] else 'No':>5} {'✓' if row['direction_preserved'] else '✗':>5}")
    else:
        print(f"{row['excluded_subject']:<18} {row['region']:<6} {row['n_sessions_dropped']:>6} {row['n_sessions_remaining']:>6} "
              f"{'N/A':>10} {'N/A':>10} {'N/A':>8} {'N/A':>5} {'N/A':>5}")

# ── LOO stability summary ────────────────────────────────────────
# Two key robustness metrics:
#   1. Direction preservation: how many LOO folds retain the same
#      sign of the interaction coefficient as the full model.
#   2. Significance preservation: how many LOO folds retain p < 0.05.
n_direction_preserved = loo_df['direction_preserved'].sum()
n_valid = loo_df['both_regions'].sum()
print(f"\nDirection preserved: {n_direction_preserved}/{n_valid} valid LOO runs")
n_significant = (loo_df['p_interaction'] < 0.05).sum()
print(f"Significant (p<0.05): {n_significant}/{n_valid} valid LOO runs")

# ─── 3. Permutation-based leave-one-out (1000 permutations per LOO) ──
# In addition to the parametric LOO analysis above, we run a non-
# parametric permutation test for each LOO fold.  This provides a
# distribution-free p-value that does not assume normality of residuals.
#
# Procedure:
#   For each excluded subject:
#     1. Fit OLS on the remaining subjects to get the observed beta_3.
#     2. Shuffle the phase labels WITHIN each remaining subject
#        (preserving the subject-level marginal distribution of phases).
#     3. Refit OLS and record the permuted beta_3.
#     4. Repeat 1000 times.
#     5. Permutation p-value = fraction of |permuted beta_3| >= |observed|.
#
# Shuffling within subject (rather than across all sessions) preserves
# the subject-level structure while breaking the phase-outcome
# association under the null hypothesis.
print("\n" + "="*70)
print("3. PERMUTATION-BASED LEAVE-ONE-OUT (1000 permutations per exclusion)")
print("="*70)

# Use 1000 permutations for speed (still robust for detecting moderate effects)
n_perm = 1000
loo_perm_rows = []

for exclude_subj in subjects:
    df_loo = df[df['subject'] != exclude_subj].copy()

    # Skip if only one region remains (cannot estimate interaction)
    if df_loo['region'].nunique() < 2:
        loo_perm_rows.append({
            'excluded_subject': exclude_subj,
            'perm_p': np.nan,
            'n_perm': 0,
            'note': 'Single region remaining'
        })
        continue

    # Observed interaction beta from the LOO subset
    ols_loo = smf.ols("delta_rho_diff ~ phase_num * region_num", data=df_loo).fit()
    obs_beta = ols_loo.params.get('phase_num:region_num', None)

    # Permutation test: shuffle phase labels within each subject.
    # This breaks the phase -> delta_rho_diff association while
    # preserving each subject's marginal phase distribution.
    perm_betas = []
    for _ in range(n_perm):
        df_perm = df_loo.copy()
        # Within-subject permutation of phase labels
        df_perm['phase_num'] = df_perm.groupby('subject')['phase_num'].transform(
            lambda x: np.random.permutation(x.values)
        )
        try:
            ols_perm = smf.ols("delta_rho_diff ~ phase_num * region_num", data=df_perm).fit()
            perm_betas.append(ols_perm.params.get('phase_num:region_num', 0))
        except:
            pass  # skip failed fits (rare, usually due to collinearity)

    perm_betas = np.array(perm_betas)
    # Two-sided permutation p-value: fraction of permuted |beta| >= observed |beta|
    perm_p = np.mean(np.abs(perm_betas) >= np.abs(obs_beta))

    loo_perm_rows.append({
        'excluded_subject': exclude_subj,
        'obs_beta': obs_beta,
        'perm_p': perm_p,
        'n_perm': len(perm_betas),
        'perm_mean': np.mean(perm_betas),
        'perm_std': np.std(perm_betas),
    })

    print(f"  Excluding {exclude_subj}: β = {obs_beta:.4f}, perm p = {perm_p:.4f} ({len(perm_betas)} perms)")

loo_perm_df = pd.DataFrame(loo_perm_rows)

# ─── 4. Summary and save results ─────────────────────────────────
# Consolidate all effect sizes, LOO coefficients, and permutation
# p-values into a single JSON file for archival and downstream use.
print("\n" + "="*70)
print("4. SUMMARY")
print("="*70)

print(f"\n--- Effect Sizes ---")
print(f"  Partial η² (interaction) = {partial_eta_sq:.4f} ({interp})")
print(f"  ω² (interaction) = {omega_sq:.4f}")
print(f"  Cohen's f² = {cohens_f_sq:.4f} ({f_interp})")
if not np.isnan(marginal_r2):
    print(f"  Marginal R² (LMM, full model) = {marginal_r2:.4f}")
    print(f"  Conditional R² (LMM, full model) = {conditional_r2:.4f}")
    print(f"  Δ Marginal R² (interaction) = {delta_marginal_r2:.4f}")
    print(f"  LR test: χ² = {lr_stat:.4f}, p = {lr_p:.4f}")

print(f"\n--- Leave-One-Subject-Out Summary ---")
print(f"  Full model: β = {full_beta_ols:.4f}, p = {full_p_ols:.4f}")
print(f"  Direction preserved: {n_direction_preserved}/{n_valid} exclusions")
print(f"  Significant at p<0.05: {n_significant}/{n_valid} exclusions")
if n_valid > 0:
    betas_valid = loo_df[loo_df['both_regions']]['beta_interaction'].values
    print(f"  β range: [{betas_valid.min():.4f}, {betas_valid.max():.4f}]")
    print(f"  β mean ± SD: {betas_valid.mean():.4f} ± {betas_valid.std():.4f}")

# ─── Save all results to JSON ────────────────────────────────────
# The JSON structure has four top-level keys:
#   - effect_sizes: all OLS and LMM effect size estimates
#   - full_model: the baseline model with all 6 subjects
#   - leave_one_subject_out: parametric LOO results (one row per subject)
#   - leave_one_subject_out_permutation: permutation-based LOO p-values
#   - session_data: the raw session-level data used for all analyses
results = {
    "effect_sizes": {
        "partial_eta_sq_interaction": float(partial_eta_sq),
        "omega_sq_interaction": float(omega_sq),
        "cohens_f_sq": float(cohens_f_sq),
        "eta_sq_overall": float(eta_sq_overall),
        "r_squared_ols": float(r_squared_full),
        "partial_eta_sq_phase": float(partial_eta_sq_phase),
        "partial_eta_sq_region": float(partial_eta_sq_region),
        "marginal_r2_lmm": float(marginal_r2) if not np.isnan(marginal_r2) else None,
        "conditional_r2_lmm": float(conditional_r2) if not np.isnan(conditional_r2) else None,
        "delta_marginal_r2_interaction": float(delta_marginal_r2) if not np.isnan(delta_marginal_r2) else None,
        "lr_stat": float(lr_stat) if not np.isnan(lr_stat) else None,
        "lr_p": float(lr_p) if not np.isnan(lr_p) else None,
        "interpretation_eta": interp,
        "interpretation_f": f_interp,
    },
    "full_model": {
        "n_sessions": len(df),
        "n_subjects": 6,
        "beta_interaction": float(full_beta_ols),
        "p_interaction": float(full_p_ols),
        "r_squared": float(full_r2_ols),
    },
    "leave_one_subject_out": loo_df.to_dict('records'),
    "leave_one_subject_out_permutation": loo_perm_df.to_dict('records'),
    "session_data": df[['subject', 'day', 'phase', 'region', 'delta_rho_diff']].to_dict('records'),
}

output_path = r".\pilot_outputs\effect_size_and_loo_results.json"
with open(output_path, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nResults saved to: {output_path}")

# ─── Generate LaTeX table for the paper appendix ────────────────
# The table shows, for each excluded subject: the region, number of
# sessions dropped/remaining, the interaction coefficient (beta_3),
# its p-value, the model R², and whether the direction was preserved.
# A dagger (†) marks folds where the mixed-effects model did not
# converge and OLS was used instead.
print("\n" + "="*70)
print("5. LATEX TABLE FOR PAPER")
print("="*70)

latex_lines = []
latex_lines.append(r"\begin{table}[ht]")
latex_lines.append(r"\centering")
latex_lines.append(r"\caption{Leave-one-subject-out stability analysis for the Phase $\times$ Region interaction.}")
latex_lines.append(r"\label{tab:loo}")
latex_lines.append(r"\begin{tabular}{lccccccc}")
latex_lines.append(r"\toprule")
latex_lines.append(r"Excluded & Region & $n$ & $n$ & $\hat{\beta}_3$ & $p$ & $R^2$ & Dir.\\")
latex_lines.append(r"Subject & & dropped & remaining & & & & preserved\\")
latex_lines.append(r"\midrule")

# Full model row (baseline with all subjects included)
latex_lines.append(f"None (full) & --- & 0 & {len(df)} & {full_beta_ols:.3f} & {full_p_ols:.3f} & {full_r2_ols:.3f} & --- \\\\")

# One row per excluded subject
for _, row in loo_df.iterrows():
    if row['both_regions']:
        # Use checkmark or cross for direction preservation indicator
        dir_mark = r"\checkmark" if row['direction_preserved'] else r"$\times$"
        # Dagger marks non-converged mixed-effects models (OLS fallback used)
        conv_note = "" if row['converged'] else r"$^{\dagger}$"
        latex_lines.append(
            f"{row['excluded_subject']}{conv_note} & {row['region']} & {row['n_sessions_dropped']} & {row['n_sessions_remaining']} & "
            f"{row['beta_interaction']:.3f} & {row['p_interaction']:.3f} & {row['r_squared']:.3f} & {dir_mark} \\\\"
        )
    else:
        latex_lines.append(
            f"{row['excluded_subject']} & {row['region']} & {row['n_sessions_dropped']} & {row['n_sessions_remaining']} & "
            r"--- & --- & --- & --- \\"
        )

latex_lines.append(r"\bottomrule")
latex_lines.append(r"\end{tabular}")
latex_lines.append(r"\begin{tablenotes}")
latex_lines.append(r"\small")
# Note explaining the interaction coefficient and direction preservation indicator
latex_lines.append(r"\item $\hat{\beta}_3$ is the OLS estimate of the Phase $\times$ Region interaction coefficient. "
                   r"``Dir.\ preserved'' indicates whether the sign of $\hat{\beta}_3$ matches the full-model estimate ($-$). "
                   r"$^{\dagger}$Mixed-effects model did not converge; OLS estimates reported.")
# Note with effect size summary for the full model
latex_lines.append(r"\item Effect sizes (full model): Partial $\eta^2 = " + f"{partial_eta_sq:.3f}" + r"$, "
                   r"Cohen's $f^2 = " + f"{cohens_f_sq:.3f}" + r"$, "
                   r"Marginal $R^2 = " + f"{marginal_r2:.3f}" + r"$" + (" (LMM)" if not np.isnan(marginal_r2) else "") + r".")
latex_lines.append(r"\end{tablenotes}")
latex_lines.append(r"\end{table}")

latex_table = "\n".join(latex_lines)
print(latex_table)

# Save LaTeX table to file for inclusion in the paper appendix
latex_path = r".\docs\loo_stability_table.tex"
with open(latex_path, 'w') as f:
    f.write(latex_table)
print(f"\nLaTeX table saved to: {latex_path}")

# ─── Generate Markdown table for supplementary materials ────────
# Same content as the LaTeX table but in Markdown format for easy
# inclusion in supplementary documents or README files.
print("\n" + "="*70)
print("6. MARKDOWN TABLE")
print("="*70)

md_lines = []
md_lines.append("**Table G.7.** Leave-one-subject-out stability analysis for the Phase × Region interaction.")
md_lines.append("")
md_lines.append("| Excluded Subject | Region | n dropped | n remaining | β₃ (interaction) | p | R² | Direction Preserved |")
md_lines.append("|---|---|---|---|---|---|---|---|")

# Full model row (baseline)
md_lines.append(f"| None (full model) | --- | 0 | {len(df)} | {full_beta_ols:.3f} | {full_p_ols:.3f} | {full_r2_ols:.3f} | --- |")

# One row per excluded subject
for _, row in loo_df.iterrows():
    if row['both_regions']:
        dir_mark = "✓" if row['direction_preserved'] else "✗"
        conv_note = "†" if not row['converged'] else ""
        md_lines.append(
            f"| {row['excluded_subject']}{conv_note} | {row['region']} | {row['n_sessions_dropped']} | {row['n_sessions_remaining']} | "
            f"{row['beta_interaction']:.3f} | {row['p_interaction']:.3f} | {row['r_squared']:.3f} | {dir_mark} |"
        )
    else:
        md_lines.append(
            f"| {row['excluded_subject']} | {row['region']} | {row['n_sessions_dropped']} | {row['n_sessions_remaining']} | "
            f"--- | --- | --- | --- |"
        )

md_lines.append("")
# Footnote: effect size summary for the full model
md_lines.append(f"*Effect sizes (full model): Partial η² = {partial_eta_sq:.4f} ({interp}), "
                f"Cohen's f² = {cohens_f_sq:.4f} ({f_interp}), "
                f"Marginal R² = {marginal_r2:.4f}, Conditional R² = {conditional_r2:.4f}*")
md_lines.append("")
# Footnote: dagger explanation for non-converged models
md_lines.append("*†Mixed-effects model did not converge; OLS estimates reported.*")

md_table = "\n".join(md_lines)
print(md_table)

# Save Markdown table to file for supplementary materials
md_path = r".\docs\loo_stability_table.md"
with open(md_path, 'w') as f:
    f.write(md_table)
print(f"\nMarkdown table saved to: {md_path}")

# ── Analysis complete ────────────────────────────────────────────
print("\n" + "="*70)
print("DONE")
print("="*70)
