# ===========================================================================
# glm_scale_powerset.R
# ---------------------------------------------------------------------------
# Commonality / power-set version of the behavioral-scale comparison. (The
# simpler one-model-per-scale script, glm_scale_comparison.R, is left intact.)
#
# BIG PICTURE
#   We have three behavioral "scales" that each describe the same foraging
#   sessions at a different granularity: micro-motifs (MM), shMoSeq hidden
#   states (HS), and DeepFeats modules/clusters (MOD). For every non-empty
#   COMBINATION of those scales we fit a ridge multinomial model that decodes
#   the 5 metabolic states from the combined per-session behavior, then measure
#   its cross-validated McFadden pseudo-R2. Three scales -> 7 models:
#       MM, HS, MOD, MM+HS, MM+MOD, HS+MOD, MM+HS+MOD.
#   From those 7 numbers we compute, per subset, a commonality component and an
#   "increment when added last" score, and we KEEP every fitted model object so
#   its coefficients can be inspected afterwards.
#
# TWO DELIBERATE MODELLING CHOICES (differ from glm_scale_comparison.R)
#   1. RAW COUNTS, no per-session row normalization. A session's total count
#      magnitude encodes how much time the mouse actually spent behaving in the
#      arena (non-arena frames are -1 = tunnel/home); that amount is itself
#      metabolic signal, so we keep it. glmnet still standardizes each COLUMN
#      (standardize = TRUE, its default), which is the right kind of scaling and,
#      unlike row normalization, preserves between-session magnitude.
#   2. All 7 models run on the SAME common session set (the intersection of the
#      three scales), with the SAME cross-validation folds and the SAME
#      covariate-only null, so the R2 values are directly comparable and the
#      commonality algebra is valid.
#
# COVARIATES / THE "NULL"
#   sex + phase are included, UNPENALIZED, in EVERY model. McFadden R2 is defined
#   relative to the sex+phase-only model, so that covariate-only fit is the R2 =
#   0 reference (the commonality "empty subset"). The decomposition therefore
#   partitions the metabolic signal carried by BEHAVIOR, over and above sex+phase.
#
# OUTPUTS (per feature set, in results/.../exported_state_sequences/)
#   * powerset_<BASIS>_<KEY>.csv  — one row per subset with:
#         model, scales, n, p, cv_mcfadden_R2, lambda, commonality, increment_last
#   * powerset_models_<BASIS>.rds        — every fitted cv.glmnet object
#         (all feature sets), so coefficients can be reloaded later.
#   After a source() call, the same objects live in the global variable POWERSET
#   (and a flattened MODELS list) so you can inspect them interactively.
#
# INSPECTING A FITTED MODEL (note: glmnet is PENALIZED, so there are no classical
# p-values / significance tests -- ridge does not produce standard errors)
#       m <- POWERSET$no_location$models[["MM+HS+MOD"]]   # a cv.glmnet object
#       coef(m, s = "lambda.1se")   # per-class coefficient vectors at the chosen lambda
#       print(m)                    # lambda path + CV summary
#       plot(m)                     # CV deviance vs lambda
#   The first ncol(Z) coefficients are the unpenalized sex/phase covariates.
#
# Run non-interactively:  Rscript glm_scale_powerset.R   (objects saved to .rds)
# Run interactively:      source("glm_scale_powerset.R") (objects also kept in env)
# ===========================================================================

# setwd("C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/analysis/11-hidden_markov/code")

suppressPackageStartupMessages(library(glmnet))   # penalized multinomial GLM (cv.glmnet, glmnet)
suppressPackageStartupMessages(library(nnet))      # multinom(): the covariate-only null model

# ---- settings (edit these) -------------------------------------------------
EXPORT_DIR <- file.path("..", "results", "local_only", "full", "exported_state_sequences")
ALPHA   <- 0                 # elastic-net mixing: 0 = ridge (keep & shrink all correlated cols)
NFOLDS  <- 5                 # cross-validation folds; folds are grouped by mouse (below)
SEED    <- 1                 # RNG seed; re-set inside each feature-set run for reproducible folds
CANON   <- c("Fed", "24hr fast", "72hr fast", "12hr refeed", "1 week refeed")  # the 5 states, in order
BASIS   <- "frame"           # "frame" = time occupancy (primary); "onset" = instance counts
MODULE_MODULAR_ONLY <- FALSE # TRUE = restrict the MODULE scale to the 39 real modules (drops nM/clusters)

# Metabolic-state target SCHEMES. The 5-state scheme decodes the states as-is;
# the 3-state scheme collapses the two fasted states into "Fasted" and the two
# refed states into "Refed" (Fed unchanged). read_long still keeps only the 5
# canonical states; a scheme just relabels the response after that.
LEVELS_5 <- CANON
LEVELS_3 <- c("Fed", "Fasted", "Refed")
collapse_3 <- function(s) {
  s[s %in% c("24hr fast", "72hr fast")]       <- "Fasted"
  s[s %in% c("12hr refeed", "1 week refeed")] <- "Refed"
  s                                            # "Fed" left as-is
}

# RUNS to compute. Each entry: an output KEY (names its files and its POWERSET
# slot), the FEATURESET table it draws from ("no_location" = main / unit only,
# "with_location" = zone / unit x zone), and the state scheme (target levels +
# relabeler). The full 7-model power-set is fit for each run. The two 5-state
# runs keep their original keys/filenames; the 3-state run is with_location only.
RUNS <- list(
  list(key = "no_location",          featureset = "no_location",   levels = LEVELS_5, relabel = identity),
  list(key = "with_location",        featureset = "with_location", levels = LEVELS_5, relabel = identity),
  list(key = "with_location_3state", featureset = "with_location", levels = LEVELS_3, relabel = collapse_3)
)

# Fixed scale order (used to make subset labels canonical) and, per scale, its
# display name, the category column in the long tables, and the main + zone CSVs.
ORD <- c("MM", "HS", "MOD")
SCALES <- list(
  MM  = list(name = "micro-motif",  cat = "micro_motif",  main = "mm_expression_long.csv",     zone = "mm_zone_expression_long.csv"),
  HS  = list(name = "hidden-state", cat = "hidden_state", main = "state_expression_long.csv",  zone = "state_zone_expression_long.csv"),
  MOD = list(name = "module",       cat = "module",       main = "module_expression_long.csv", zone = "module_zone_expression_long.csv")
)

# ---- helpers ---------------------------------------------------------------

# Pick which count column a scale's table should use for the current BASIS.
# Returns "frame_count" when BASIS is "frame" AND that column exists and is not
# entirely empty; otherwise falls back to "onset_count" (e.g. an old module file
# with a blank frame_count).
value_for <- function(d) {
  if (BASIS == "frame" && "frame_count" %in% names(d) && any(!is.na(d$frame_count)))
    "frame_count" else "onset_count"
}

# A scale-agnostic session key. session_id strings happen to match across the
# three tables too, but folder/trial/arena is guaranteed identical, so we key on
# that. Returns e.g. "72hr_fast|4|1".
skey <- function(d) paste(d$folder, d$trial, d$arena, sep = "|")

# Canonical label for a set of scale codes, always written in ORD order, so that
# e.g. keyf(c("HS","MM")) and keyf(c("MM","HS")) both give "MM+HS". Used as the
# lookup key for R2 values and the model list.
keyf <- function(v) paste(v[order(match(v, ORD))], collapse = "+")

# Read one long table and keep only rows whose metabolic_state is one of the 5
# canonical states. (NA-on-value filtering happens later, once the count column
# for this scale/basis is known.) Returns NULL if the file is absent.
read_long <- function(fname) {
  p <- file.path(EXPORT_DIR, fname)
  if (!file.exists(p)) return(NULL)
  d <- read.csv(p, stringsAsFactors = FALSE)
  d[d$metabolic_state %in% CANON, ]
}

# The module tables carry a `modular` flag (39 real modules vs other clusters).
# pandas writes it as "True"/"False"; R may read it as logical or as text, so
# accept every spelling.
is_modular_row <- function(d) as.character(d$modular) %in% c("TRUE", "True", "true")

# Turn a long table into a RAW session x feature count matrix (NO normalization).
#   keycols : the column(s) that define a feature -- the unit alone (no_location)
#             or unit + zone (with_location).
#   valcol  : which count column to sum (frame_count or onset_count).
#   code    : scale code, prepended to every column name ("MM:3", "HS:7", ...) so
#             columns stay unique when several scales are concatenated.
# xtabs sums the value into a (session x feature) table; missing cells become 0.
to_wide_raw <- function(d, keycols, valcol, code) {
  key  <- factor(skey(d))                                     # rows = sessions
  feat <- if (length(keycols) == 1) factor(d[[keycols]])      # cols = unit ...
          else factor(do.call(paste, c(d[keycols], sep = "_")))  # ... or unit_zone
  tmp  <- data.frame(key = key, feat = feat, val = d[[valcol]])
  m <- as.matrix(unclass(xtabs(val ~ key + feat, data = tmp)))# summed raw counts
  m[is.na(m)] <- 0
  colnames(m) <- paste(code, colnames(m), sep = ":")          # namespace the columns
  m
}

# Summed multinomial deviance (-2 * sum of log P(true class)) over a set of rows.
# P is a (rows x classes) probability matrix; we align its columns to the factor
# levels of y, pluck the probability of each row's true class, floor it away from
# 0, and sum. Lower = better fit.
dev_sum <- function(y, P) {
  P   <- P[, match(levels(y), colnames(P)), drop = FALSE]     # align class columns
  idx <- cbind(seq_along(y), as.integer(y))                   # (row, true-class) index pairs
  -2 * sum(log(pmax(P[idx], 1e-15)))
}

# Fit the FULL model for one design X (behavioral features) + Z (covariates):
#   * choose lambda by CV on the fixed folds,
#   * then, fold by fold, refit at that lambda and accumulate held-out deviance,
#   * and also keep the cv.glmnet object itself (fit on ALL rows along the whole
#     lambda path) so coefficients can be inspected later.
# Covariates Z are included UNPENALIZED (penalty.factor 0); features are ridge-
# penalized (penalty.factor 1).
cv_fit_full <- function(X, Z, y, foldid) {
  ncov <- ncol(Z)
  Xf   <- if (ncov > 0) cbind(Z, X) else X                    # covariates first, then features
  pf   <- c(rep(0, ncov), rep(1, ncol(X)))                    # 0 = unpenalized, 1 = ridge
  cvfit <- cv.glmnet(Xf, y, family = "multinomial", alpha = ALPHA, foldid = foldid,
                     penalty.factor = pf, type.measure = "deviance")
  lam <- cvfit$lambda.1se                                     # the sparser "1-SE" lambda
  dm  <- 0                                                    # accumulated held-out deviance
  true_all <- character(0); pred_all <- character(0)          # collect OUT-OF-FOLD labels for the confusion matrix
  for (k in sort(unique(foldid))) {
    tr <- foldid != k; te <- foldid == k                      # train / held-out fold split
    fit <- glmnet(Xf[tr, , drop = FALSE], y[tr], family = "multinomial",
                  alpha = ALPHA, lambda = lam, penalty.factor = pf)
    Parr <- predict(fit, Xf[te, , drop = FALSE], s = lam, type = "response")  # (rows x class x 1)
    P <- matrix(Parr, nrow = dim(Parr)[1], ncol = dim(Parr)[2],
                dimnames = list(NULL, dimnames(Parr)[[2]]))    # drop the trailing dim
    dm <- dm + dev_sum(y[te], P)
    pc <- colnames(P)[max.col(P, ties.method = "first")]      # predicted class = argmax probability
    true_all <- c(true_all, as.character(y[te]))              # this fold's held-out truths
    pred_all <- c(pred_all, pc)                               # this fold's held-out predictions
  }
  # pool all folds' held-out predictions into ONE confusion matrix (rows = true
  # class, cols = predicted class); every session appears exactly once.
  lev <- levels(y)
  cm  <- table(true = factor(true_all, levels = lev), pred = factor(pred_all, levels = lev))
  list(dev = dm, lambda = lam, p = ncol(X), cvfit = cvfit, confusion = cm)  # + held-out confusion
}

# Held-out deviance of the covariate-only NULL (sex + phase, no behavior) over
# the same folds. This is the denominator shared by every subset's McFadden R2.
# If there are no covariates, fall back to class base rates.
cv_dev_null <- function(Z, y, foldid) {
  dn <- 0
  for (k in sort(unique(foldid))) {
    tr <- foldid != k; te <- foldid == k
    if (ncol(Z) > 0) {
      nd   <- data.frame(.y = y[tr], Z[tr, , drop = FALSE], check.names = TRUE)
      nfit <- nnet::multinom(.y ~ ., data = nd, trace = FALSE)          # covariate-only softmax
      Pn   <- predict(nfit, newdata = data.frame(Z[te, , drop = FALSE], check.names = TRUE), type = "probs")
      if (is.null(dim(Pn))) Pn <- matrix(Pn, nrow = 1, dimnames = list(NULL, names(Pn)))
    } else {
      base <- prop.table(table(factor(y[tr], levels = levels(y))))      # just the class frequencies
      Pn   <- matrix(base, nrow = sum(te), ncol = length(base), byrow = TRUE,
                     dimnames = list(NULL, names(base)))
    }
    dn <- dn + dev_sum(y[te], Pn)
  }
  dn
}

# Drop feature columns that are constant across the common sessions (sd == 0);
# a constant column carries no information and would break standardization.
drop_zero_var <- function(X) X[, apply(X, 2, function(col) stats::sd(col) > 0), drop = FALSE]

# All subsets (including the empty set) of a character vector, as a list of
# character vectors. Used by the commonality formula.
subsets_of <- function(v) {
  out <- list(character(0))                                   # start with the empty set
  for (k in seq_along(v)) out <- c(out, combn(v, k, simplify = FALSE))
  out
}

# Tidy the coefficients of a fitted cv.glmnet into a data.frame: one row per
# predictor (plus the intercept), one column per metabolic-state class, at the
# chosen lambda. These are the PARAMETERS you asked about -- the (shrunken)
# coefficients on the original scale. glmnet is penalized, so there are NO
# standard errors / p-values; magnitude is the only importance signal here (and
# to compare predictors fairly, scale each row by that column's SD, since a raw
# frame-count coef and a raw onset coef live on different scales).
coef_table <- function(m, s = "lambda.1se") {
  cl  <- coef(m, s = s)                                       # list: one sparse matrix per class
  mat <- sapply(cl, function(x) as.numeric(x))               # -> (predictors+1) x classes matrix
  rownames(mat) <- rownames(cl[[1]])                         # predictor names (incl "(Intercept)")
  colnames(mat) <- names(cl)                                 # class names
  as.data.frame(mat)
}

# Precision / recall / F1 from a confusion matrix (rows = true, cols = predicted).
# All are pure functions of the matrix, so a matrix built from held-out (CV)
# predictions yields cross-validated metrics with no refitting.
#   precision_c = TP_c / (all predicted c)   -- when it predicts c, how often right
#   recall_c    = TP_c / (all true c)        -- of the true c, how many recovered
#   F1_c        = harmonic mean of the two   = 2*P*R/(P+R)
# macro_F1 = unweighted mean over classes (each state counts equally, good under
# imbalance); weighted_F1 = mean weighted by class support; accuracy = micro-F1.
metrics_from_confusion <- function(cm) {
  cm  <- as.matrix(cm)
  tp  <- diag(cm)
  support  <- rowSums(cm)                                    # # true instances per class
  predtot  <- colSums(cm)                                    # # predicted per class
  precision <- ifelse(predtot > 0, tp / predtot, NA_real_)
  recall    <- ifelse(support > 0, tp / support,  NA_real_)
  f1 <- 2 * precision * recall / (precision + recall)
  f1[is.na(f1)] <- 0                                         # undefined (no preds/support) -> 0
  list(per_class = data.frame(class = rownames(cm), precision = precision,
                              recall = recall, f1 = f1, support = support, row.names = NULL),
       macro_f1    = mean(f1),
       weighted_f1 = sum(f1 * support) / sum(support),
       accuracy    = sum(tp) / sum(cm))
}

# ===========================================================================
# run_powerset(): do the whole thing for ONE run and return everything.
#   KEY        = output/label for this run (e.g. "with_location_3state")
#   FEATURESET = which table to read ("no_location" main / "with_location" zone)
#   levels     = target metabolic-state classes (5-state or collapsed 3-state)
#   relabel    = function mapping the 5 canonical states -> the target classes
# Called once per entry of RUNS at the bottom of the file.
# ===========================================================================
run_powerset <- function(KEY, FEATURESET, state_levels, relabel) {
  set.seed(SEED)   # re-seed so folds are reproducible (and identical across runs)
  cat(sprintf("\n########## RUN = %s   (FEATURESET = %s, %d states, BASIS = %s, MODULE_MODULAR_ONLY = %s) ##########\n\n",
              KEY, FEATURESET, length(state_levels), BASIS, MODULE_MODULAR_ONLY))

  # ---- 1. load each scale as a raw count matrix + its per-session metadata --
  blocks <- list()   # code -> (session x feature) raw count matrix
  metas  <- list()   # code -> data.frame(key, metabolic_state, mouse_uid, sex, phase)
  for (code in ORD) {
    sc    <- SCALES[[code]]
    fname <- if (FEATURESET == "no_location") sc$main else sc$zone   # main or zone table
    d     <- read_long(fname)
    if (is.null(d)) { message("skip ", sc$name, " (missing ", fname, ")"); next }
    if (code == "MOD" && MODULE_MODULAR_ONLY && "modular" %in% names(d))
      d <- d[is_modular_row(d), ]                                     # optional module restriction
    valcol  <- value_for(d)                                          # frame_count or onset_count
    d       <- d[!is.na(d[[valcol]]), ]                              # drop rows with no value
    keycols <- if (FEATURESET == "no_location") sc$cat else c(sc$cat, "zone")
    blocks[[code]] <- to_wide_raw(d, keycols, valcol, code)          # RAW count matrix
    md <- d[!duplicated(skey(d)), ]                                  # one metadata row per session
    metas[[code]] <- data.frame(key = skey(md), metabolic_state = md$metabolic_state,
                                mouse_uid = md$mouse_uid, sex = md$sex, phase = md$phase,
                                stringsAsFactors = FALSE)
    cat(sprintf("  loaded %-12s basis=%-11s cols=%-5d sessions=%d\n",
                sc$name, valcol, ncol(blocks[[code]]), nrow(blocks[[code]])))
  }
  codes <- names(blocks)   # scales that actually loaded (normally MM, HS, MOD)

  # ---- 2. common session set (intersection) + covariate-complete ------------
  common   <- Reduce(intersect, lapply(blocks, rownames))           # sessions present in ALL scales
  meta_all <- do.call(rbind, metas)                                 # stack per-scale metadata
  meta_all <- meta_all[!duplicated(meta_all$key), ]                 # one row per session
  rownames(meta_all) <- meta_all$key
  meta <- meta_all[common, , drop = FALSE]                          # metadata for the common sessions
  ok <- meta$metabolic_state %in% CANON &                           # keep only fully-usable sessions
        !is.na(meta$sex)   & nzchar(meta$sex) &
        !is.na(meta$phase) & nzchar(meta$phase) &
        !is.na(meta$mouse_uid) & nzchar(meta$mouse_uid)
  common <- common[ok]; meta <- meta[ok, , drop = FALSE]
  cat(sprintf("\n  common sessions used by ALL 7 models: %d\n", length(common)))

  y     <- droplevels(factor(relabel(meta$metabolic_state), levels = state_levels)) # response: 5- or collapsed 3-state
  mouse <- meta$mouse_uid                                           # grouping variable for CV

  # ---- 3. fixed CV folds by mouse (assigned ONCE; reused by every model) -----
  mice  <- unique(mouse)
  mfold <- sample(rep_len(seq_len(NFOLDS), length(mice)))           # spread mice across folds
  names(mfold) <- mice
  foldid <- as.integer(mfold[mouse])                               # each session inherits its mouse's fold

  # ---- 4. covariate design (sex + phase), identical for every model ----------
  covdf  <- data.frame(sex = factor(meta$sex), phase = factor(meta$phase))
  cterms <- c(if (nlevels(covdf$sex)   >= 2) "sex",               # include a covariate only if it varies
              if (nlevels(covdf$phase) >= 2) "phase")
  Z <- if (length(cterms)) {
    model.matrix(reformulate(cterms), data = covdf)[, -1, drop = FALSE]  # drop the intercept column
  } else {
    matrix(0, length(common), 0)                                  # no covariates -> 0-column matrix
  }

  # ---- 5. align each block to the common sessions & drop constant columns ----
  blocks <- lapply(blocks, function(X) drop_zero_var(X[common, , drop = FALSE]))

  # ---- 6. shared covariate-only null deviance (the R2 denominator) -----------
  dn <- cv_dev_null(Z, y, foldid)

  # ---- 7. fit every non-empty subset ----------------------------------------
  subsets <- do.call(c, lapply(seq_along(codes),                   # all non-empty subsets of the scales
                               function(k) combn(codes, k, simplify = FALSE)))
  R2     <- setNames(numeric(length(subsets)), vapply(subsets, keyf, "")) # subset label -> CV R2
  models <- list()                                                 # subset label -> cv.glmnet object
  confus <- list()                                                 # subset label -> held-out confusion matrix
  info   <- list()                                                 # subset label -> (nscales, p, lambda)
  cat("\n  fitting", length(subsets), "subset models (raw counts, shared folds):\n")
  for (ss in subsets) {
    X   <- do.call(cbind, blocks[ss])                              # concatenate the scales' feature blocks
    r   <- cv_fit_full(X, Z, y, foldid)                            # fit + CV deviance + confusion + keep model
    lab <- keyf(ss)
    R2[lab]     <- 1 - r$dev / dn                                  # cross-validated McFadden pseudo-R2
    models[[lab]] <- r$cvfit                                       # <-- the inspectable model object
    confus[[lab]] <- r$confusion                                   # <-- held-out (CV) confusion matrix
    info[[lab]]   <- list(scales = length(ss), p = r$p, lambda = r$lambda)
    acc <- sum(diag(r$confusion)) / sum(r$confusion)               # overall out-of-fold accuracy
    cat(sprintf("    %-16s p=%-5d CV McFadden R2 = %.4f  acc = %.3f\n", lab, r$p, R2[lab], acc))
  }

  # ---- 8. per-subset commonality and "increment when added last" -------------
  # getR2(v): CV R2 of the model on the scale set v (0 for the empty set).
  getR2 <- function(v) if (length(v) == 0) 0 else R2[[keyf(v)]]
  # commonality component of subset S (general inclusion-exclusion; see notes):
  #   C(S) = - sum_{W subset of S} (-1)^|W| * R2( (allcodes \ S) union W )
  commonality_of <- function(S) {
    compl <- setdiff(codes, S)                                     # scales NOT in S (kept in every term)
    val <- 0
    for (W in subsets_of(S))                                       # sweep subsets of S with alternating sign
      val <- val + (-1)^length(W) * getR2(c(compl, W))
    -val
  }
  # increment when S is added LAST = R2(all scales) - R2(all scales except S).
  increment_of <- function(S) getR2(codes) - getR2(setdiff(codes, S))

  # ---- 9. assemble the results table (R2, commonality, increment, F1) -------
  rows <- lapply(subsets, function(ss) {
    lab <- keyf(ss)
    mt  <- metrics_from_confusion(confus[[lab]])             # held-out accuracy / F1 for this model
    data.frame(model = lab, scales = info[[lab]]$scales, n = length(common),
               p = info[[lab]]$p, cv_mcfadden_R2 = round(R2[lab], 4),
               lambda = signif(info[[lab]]$lambda, 3),
               commonality    = round(commonality_of(ss), 4),      # commonality component
               increment_last = round(increment_of(ss), 4),        # added-last increment
               accuracy    = round(mt$accuracy, 4),                # held-out overall accuracy
               macro_f1    = round(mt$macro_f1, 4),                # unweighted mean per-class F1
               weighted_f1 = round(mt$weighted_f1, 4),             # support-weighted F1
               row.names = NULL)
  })
  res <- do.call(rbind, rows)

  # per-class precision/recall/F1 (long) for every model, from the held-out matrices
  classmetrics <- do.call(rbind, lapply(subsets, function(ss) {
    lab <- keyf(ss)
    data.frame(model = lab, metrics_from_confusion(confus[[lab]])$per_class, row.names = NULL)
  }))

  # ---- 10. console commonality decomposition (3-scale case) -----------------
  if (all(ORD %in% codes)) {
    g    <- function(...) getR2(c(...))
    Rall <- g("MM", "HS", "MOD")
    uniq <- c(MM = commonality_of("MM"), HS = commonality_of("HS"), MOD = commonality_of("MOD"))
    shrd <- c("MM&HS"     = commonality_of(c("MM","HS")),
              "MM&MOD"    = commonality_of(c("MM","MOD")),
              "HS&MOD"    = commonality_of(c("HS","MOD")),
              "MM&HS&MOD" = commonality_of(c("MM","HS","MOD")))
    cat("\n==== each scale's UNIQUE held-out contribution (added-last increment) ====\n")
    print(round(uniq, 4))
    cat(sprintf("\n==== full commonality decomposition (sums to R2(MM+HS+MOD) = %.4f) ====\n", Rall))
    print(round(c(uniq, shrd), 4))
    cat("\nNOTE: commonality assumes a MONOTONE R2. Held-out CV McFadden is not\n")
    cat("  guaranteed monotone, so 'unique' parts can go slightly negative and the\n")
    cat("  'shared' parts are heuristic.\n")
  }

  # ---- 11. held-out confusion matrix for the full model (quick look) --------
  full_lab <- keyf(codes)
  cat(sprintf("\n==== held-out (CV) confusion matrix — full model %s  [rows=true, cols=predicted] ====\n", full_lab))
  print(confus[[full_lab]])

  # ---- 12. save the per-run results CSV -------------------------------------
  cat("\n==== subset models (raw counts, common session set, shared folds) ====\n")
  print(res, row.names = FALSE)
  out <- file.path(EXPORT_DIR, sprintf("powerset_%s_%s.csv", BASIS, KEY))
  write.csv(res, out, row.names = FALSE)
  cat("\nsaved ->", out, "\n")

  # return everything so the caller can keep it in the environment / save it
  list(res = res, models = models, confusion = confus, classmetrics = classmetrics,
       R2 = R2, common = common, y = y, foldid = foldid, Z = Z)
}

# ===========================================================================
# Run the power-set for every entry of RUNS (each keyed by its output KEY, incl.
# the 3-state with_location run). Because these assignments are at the TOP LEVEL,
# source()-ing this file leaves POWERSET (and MODELS) in your workspace for
# interactive inspection; running via Rscript still writes the .rds below.
# ===========================================================================
POWERSET <- list()
for (r in RUNS)
  POWERSET[[r$key]] <- run_powerset(r$key, r$featureset, r$levels, r$relabel)

# Flatten the fitted models into one convenience list keyed "runkey:subset"
# (e.g. MODELS[["with_location_3state:MM+HS+MOD"]]).
MODELS <- list()
for (fs in names(POWERSET))
  for (lab in names(POWERSET[[fs]]$models))
    MODELS[[paste(fs, lab, sep = ":")]] <- POWERSET[[fs]]$models[[lab]]

# Save everything (fitted models, confusion matrices, results) as ONE .rds.
# Reload with:  P <- readRDS(<rds>)   (POWERSET holds models + confusion + results)
models_rds <- file.path(EXPORT_DIR, sprintf("powerset_models_%s.rds", BASIS))
saveRDS(POWERSET, models_rds)

# Held-out (CV) confusion matrices, gathered as CONFUSION[[featureset]][[subset]]
# (rows = true class, cols = predicted). Saved as an .rds (nested list of tables)
# and a tidy long CSV readable without R (featureset, model, true, pred, count).
CONFUSION <- list()
for (fs in names(POWERSET)) CONFUSION[[fs]] <- POWERSET[[fs]]$confusion
conf_rds <- file.path(EXPORT_DIR, sprintf("powerset_confusion_%s.rds", BASIS))
saveRDS(CONFUSION, conf_rds)
conf_rows <- list()
for (fs in names(CONFUSION))
  for (lab in names(CONFUSION[[fs]])) {
    dfm <- as.data.frame(CONFUSION[[fs]][[lab]])            # columns: true, pred, Freq
    dfm$featureset <- fs; dfm$model <- lab
    conf_rows[[length(conf_rows) + 1]] <- dfm[, c("featureset", "model", "true", "pred", "Freq")]
  }
conf_long <- do.call(rbind, conf_rows)
names(conf_long)[names(conf_long) == "Freq"] <- "count"
conf_csv <- file.path(EXPORT_DIR, sprintf("powerset_confusion_%s.csv", BASIS))
write.csv(conf_long, conf_csv, row.names = FALSE)

# Per-class precision/recall/F1 for every model x feature set, in one tidy CSV.
cm_rows <- list()
for (fs in names(POWERSET)) {
  m <- POWERSET[[fs]]$classmetrics; m$featureset <- fs
  cm_rows[[fs]] <- m[, c("featureset", "model", "class", "precision", "recall", "f1", "support")]
}
classmetrics_long <- do.call(rbind, cm_rows)
classmetrics_csv <- file.path(EXPORT_DIR, sprintf("powerset_classmetrics_%s.csv", BASIS))
write.csv(classmetrics_long, classmetrics_csv, row.names = FALSE)

cat("\n===========================================================================\n")
cat("Fitted models kept in memory as POWERSET[[featureset]]$models[[subset]]\n")
cat("  and flattened as MODELS[[\"featureset:subset\"]].\n")
cat(sprintf("Saved: %s  (P <- readRDS(...))\n", models_rds))
cat("\nHeld-out (CV) confusion matrices: CONFUSION[[featureset]][[subset]]\n")
cat(sprintf("  saved: %s  and  %s\n", conf_rds, conf_csv))
cat("  e.g.  POWERSET$no_location$confusion[[\"MM+HS+MOD\"]]   # rows=true, cols=predicted\n")
cat("Per-model accuracy / macro_f1 / weighted_f1 are columns in the results CSV;\n")
cat(sprintf("  per-class precision/recall/F1 saved: %s\n", classmetrics_csv))
cat("\nInspecting a model (glmnet is PENALIZED -> coefficients only, NO p-values):\n")
cat("  m <- MODELS[[\"no_location:MM+HS+MOD\"]]\n")
cat("  coef_table(m)                # tidy per-class coefficients at lambda.1se (params you asked for)\n")
cat("  coef(m, s = \"lambda.1se\")    # raw glmnet form (first rows = sex/phase, unpenalized)\n")
cat("  print(m); plot(m)            # CV curve / lambda path\n")
cat("  m$lambda.1se; min(m$cvm)      # chosen penalty; best held-out CV deviance\n")
cat("For classical significance you need an UNPENALIZED fit (feasible only for a\n")
cat("  low-p single scale), e.g.:  nnet::multinom(y ~ ., data=...); then\n")
cat("  summary()/z = coef/SE, or car::Anova(fit, type=2) for per-predictor LR tests.\n")
cat("===========================================================================\n")
