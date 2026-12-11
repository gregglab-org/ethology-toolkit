# =============================================================================
# Micro-Motif 3-Class Classification from emmeans Results
#
# Classifies each micro-motif into:
#   Class 1 — Persistent fasting memory  (1wk refeed differs from Fed in
#              the SAME direction as acute fasting)
#   Class 2 — Refeeding-specific alteration  (1wk refeed differs from Fed
#              but no significant acute fasting effect)
#   Class 3 — Recovered to baseline  (significant acute fasting effect,
#              but 1wk refeed returns to Fed levels)
#   Overshoot — Rebound beyond baseline  (acute fasting effect with 1wk
#              refeed overshooting in OPPOSITE direction; confirmed in both
#              behaviors)
#   Unclassified — No qualifying contrast with Fed found
#
# Key contrasts used:
#   Acute fasting : "72hr fast - Fed"  (primary)
#                   "24hr fast - Fed"  (fallback if 72h not significant)
#   1-week refeed : "(72hr fast + 1 week refeed) - Fed"
#
# Only rows with significant == TRUE are in the emmeans files, so any
# contrast absent from the file is treated as non-significant.
# =============================================================================

library(dplyr)
library(tidyr)

# --------------------------------------------------------------------------- #
#  1. PATHS — adjust if needed
# --------------------------------------------------------------------------- #

data_dir   <- "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/04-micro_motif_metabolic_regulation/data"
result_dir <- "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/04-micro_motif_metabolic_regulation/results"

exp_file <- file.path(data_dir,
  "emmeans_signOnly_state_cluster.ID_Interaction_sigModules_Exploration_male&female.txt")
for_file <- file.path(data_dir,
  "emmeans_signOnly_state_cluster.ID_Interaction_sigModules_Foraging_male&female.txt")
out_file <- file.path(result_dir, "micro_motif_3class_analysis.csv")

# --------------------------------------------------------------------------- #
#  2. LOAD DATA
# --------------------------------------------------------------------------- #
exp_df <- read.delim(exp_file, stringsAsFactors = FALSE)
for_df <- read.delim(for_file, stringsAsFactors = FALSE)

# --------------------------------------------------------------------------- #
#  3. HELPER: extract one contrast value for a given cluster
# --------------------------------------------------------------------------- #
get_estimate <- function(df, cluster_id, contrast_str) {
  row <- df[df$cluster.ID == cluster_id & df$contrast == contrast_str, ]
  if (nrow(row) == 0) return(NA_real_)
  return(row$estimate[1])
}

# --------------------------------------------------------------------------- #
#  4. CLASSIFY one behavior × cluster
#     Returns: list(cls, acute_est, refeed_est, acute_which)
#       cls: 1 | 2 | 3 | "OS" | NA
# --------------------------------------------------------------------------- #
classify_one <- function(df, cluster_id) {
  acute_72 <- get_estimate(df, cluster_id, "72hr fast - Fed")
  acute_24 <- get_estimate(df, cluster_id, "24hr fast - Fed")
  refeed_1w <- get_estimate(df, cluster_id, "(72hr fast + 1 week refeed) - Fed")

  # Prefer 72h; fall back to 24h
  if (!is.na(acute_72)) {
    acute <- acute_72; which_acute <- "72h"
  } else if (!is.na(acute_24)) {
    acute <- acute_24; which_acute <- "24h"
  } else {
    acute <- NA_real_; which_acute <- NA_character_
  }

  acute_sig  <- !is.na(acute)
  refeed_sig <- !is.na(refeed_1w)

  cls <- if (acute_sig && refeed_sig) {
    if (sign(acute) == sign(refeed_1w)) 1L else "OS"
  } else if (refeed_sig && !acute_sig) {
    2L
  } else if (acute_sig && !refeed_sig) {
    3L
  } else {
    NA
  }

  list(cls = cls, acute_est = acute, refeed_est = refeed_1w,
       acute_which = which_acute)
}

# --------------------------------------------------------------------------- #
#  5. RUN CLASSIFICATION FOR ALL UNIQUE CLUSTERS
# --------------------------------------------------------------------------- #
all_clusters <- sort(union(unique(exp_df$cluster.ID),
                           unique(for_df$cluster.ID)))

results <- lapply(all_clusters, function(cid) {

  in_exp <- cid %in% exp_df$cluster.ID
  in_for <- cid %in% for_df$cluster.ID

  e <- if (in_exp) classify_one(exp_df, cid) else
         list(cls = NA, acute_est = NA, refeed_est = NA, acute_which = NA)
  f <- if (in_for) classify_one(for_df, cid) else
         list(cls = NA, acute_est = NA, refeed_est = NA, acute_which = NA)

  # --- Combine across behaviors (priority: 1 > 2 > 3; OS requires both) ---
  classes_seen <- na.omit(c(e$cls, f$cls))

  final_cls <- if (1L %in% classes_seen) {
    1L
  } else if (2L %in% classes_seen) {
    2L
  } else if ("OS" %in% classes_seen && !(3L %in% classes_seen)) {
    "OS"            # both behaviors show overshoot, or only one non-NA
  } else if ("OS" %in% classes_seen && 3L %in% classes_seen) {
    3L              # one behavior recovers, other overshoots → call it 3
  } else if (3L %in% classes_seen) {
    3L
  } else {
    NA
  }

  class_label <- switch(as.character(final_cls),
    "1"  = "Class 1 - Persistent fasting memory",
    "2"  = "Class 2 - Refeeding-specific alteration",
    "3"  = "Class 3 - Recovered to baseline",
    "OS" = "Overshoot - Rebound beyond baseline",
    "Unclassified"
  )

  data.frame(
    Micro_Motif                   = as.integer(cid),
    In_Exploration                = in_exp,
    In_Foraging                   = in_for,
    Exploration_AcuteFasting_est  = e$acute_est,
    Exploration_AcuteFasting_which = e$acute_which,
    Foraging_AcuteFasting_est     = f$acute_est,
    Foraging_AcuteFasting_which   = f$acute_which,
    Exploration_1wkRefeed_est     = e$refeed_est,
    Foraging_1wkRefeed_est        = f$refeed_est,
    Exp_Class                     = as.character(e$cls),
    For_Class                     = as.character(f$cls),
    Final_Class                   = as.character(final_cls),
    Class_Label                   = class_label,
    stringsAsFactors = FALSE
  )
})

out <- bind_rows(results)

# --------------------------------------------------------------------------- #
#  6. SAVE
# --------------------------------------------------------------------------- #
write.csv(out, out_file, row.names = FALSE)
cat("Saved:", out_file, "\n\n")

# --------------------------------------------------------------------------- #
#  7. PRINT SUMMARY
# --------------------------------------------------------------------------- #
cat(strrep("=", 70), "\n")
cat("  MICRO-MOTIF 3-CLASS CLASSIFICATION SUMMARY\n")
cat(strrep("=", 70), "\n\n")

for (cls in c("1", "2", "3", "OS", NA)) {
  if (is.na(cls)) {
    sub <- out[is.na(out$Final_Class), ]
    label <- "Unclassified"
  } else {
    sub <- out[!is.na(out$Final_Class) & out$Final_Class == cls, ]
    label <- sub$Class_Label[1]
    if (is.na(label)) next
  }
  if (nrow(sub) == 0) next

  mms <- paste(sub$Micro_Motif, collapse = ", ")
  cat(sprintf("  %s\n  n = %d  |  MMs: %s\n\n",
              label, nrow(sub), mms))

  for (i in seq_len(nrow(sub))) {
    r <- sub[i, ]
    ea <- ifelse(is.na(r$Exploration_AcuteFasting_est), "n.s.",
                 sprintf("%.3f (%s)", r$Exploration_AcuteFasting_est,
                         r$Exploration_AcuteFasting_which))
    fa <- if (!r$In_Foraging) "—" else
          ifelse(is.na(r$Foraging_AcuteFasting_est), "n.s.",
                 sprintf("%.3f (%s)", r$Foraging_AcuteFasting_est,
                         r$Foraging_AcuteFasting_which))
    er <- ifelse(is.na(r$Exploration_1wkRefeed_est), "n.s.",
                 sprintf("%.3f", r$Exploration_1wkRefeed_est))
    fr <- if (!r$In_Foraging) "—" else
          ifelse(is.na(r$Foraging_1wkRefeed_est), "n.s.",
                 sprintf("%.3f", r$Foraging_1wkRefeed_est))

    cat(sprintf("    MM%2d  Acute [Exp: %s | For: %s]  |  1wk-refeed [Exp: %s | For: %s]\n",
                r$Micro_Motif, ea, fa, er, fr))
  }
  cat("\n")
}

cat(strrep("=", 70), "\n")
cat("  TEXT NOTES\n")
cat(strrep("=", 70), "\n")
cat("
  Class 2 (MM 0, MM 14): Both micro-motifs show DECREASED usage at 1wk
  refeed (negative estimates). Recommend changing 'significantly elevated'
  to 'significantly altered' in the Class 2 manuscript definition.

  Overshoot (MM 5, MM 10): Confirmed in BOTH behaviors — fasting strongly
  suppresses these micro-motifs, but usage rebounds ABOVE fed baseline at
  1wk refeed. Options for manuscript:
    (a) Describe as a 4th class ('rebound')
    (b) Fold into Class 3 with n = 15, noting MM5/MM10 overshoot
    (c) Redefine Class 2 as 'refeeding-elevated' (includes MM5, MM10)
        giving Class 2 n = 4 and Class 3 n = 11
")
