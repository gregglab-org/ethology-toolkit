rm(list=ls())

library(dplyr)
library(tidyr)
library(stringr)

df <- read.csv(file="~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/MouseTrackingModels/pose_clustering_3frames/cluster_count_by_location/clustering_21.csv")

head(df)

Clustering = df
head(Clustering)
dim(Clustering)

# keep only rows with no missing values
Clustering <- Clustering[complete.cases(Clustering), ]
dim(Clustering)

# change Female Fed ID 6 to 26

Clustering$Mouse.ID[Clustering$Mouse.ID == 6 & Clustering$Sex == "Female"] <- 36
Clustering$Mouse.ID[Clustering$Mouse.ID == 2 & Clustering$Sex == "Female"] <- 26

# Clustering[Clustering$Mouse.ID == 26,]

# Add 100 to Refed Mouse.IDs to make IDs unique

Clustering$Mouse.ID <- as.numeric(Clustering$Mouse.ID)
Clustering <- Clustering %>%
	mutate(Mouse.ID=ifelse(Fasting.state=="72hr fast + 12hr refeed",Mouse.ID + 100,Mouse.ID))
	
Clustering <- Clustering %>%
	mutate(Mouse.ID=ifelse(Fasting.state=="72hr fast + 1 week refeed",Mouse.ID + 100,Mouse.ID))	

length(unique(Clustering$Mouse.ID))

# remove Mouse.ID 3 because mouse did not appear during Exploration phase

#Clustering[Clustering$Mouse.ID == 3,]
Clustering = Clustering[!Clustering$Mouse.ID == 3,]
Clustering = Clustering[!Clustering$Mouse.ID == 11,]

length(unique(Clustering$Mouse.ID))

# Make cluster.ID a factor
Clustering$cluster.ID <- as.factor(Clustering$cluster.ID)
class(Clustering$cluster.ID)

# Remove cluster -1 (mice not present)
Clustering = Clustering[!Clustering$cluster.ID == -1,]


# SELECT ZONES OF INTEREST



# Pot =  Pot1, Pot2, Pot3, Pot4, TunnelZone
# Thigmo =  Center, Intermediate, Wall

Pot = Clustering %>%
   filter(zone.ID %in% c("in_pot1_zone", "in_pot2_zone", "in_pot3_zone", "in_pot4_zone","in_tunnel_zone") )

Pot$cluster_zone.ID <- paste(Pot$cluster.ID , Pot$zone.ID, sep="_")


Pot$Fasting.state = as.factor(Pot$Fasting.state)
Pot$cluster.ID = as.factor(Pot$cluster.ID)
Pot$zone.ID = as.factor(Pot$zone.ID)
Pot$cluster_zone.ID = as.factor(Pot$cluster_zone.ID)
Pot$Phase = as.factor(Pot$Phase)
Pot$Sex = as.factor(Pot$Sex)

head(Pot)

### Select data
datain = Pot[Pot$Phase == "Exploration", ]
datain = datain[datain$zone.ID == "in_pot4_zone",]
head(datain)
library(glmmTMB)

full <- glmmTMB(cluster.counts ~ Sex + (Fasting.state * cluster_zone.ID) + (1 | Mouse.ID),
        data = datain,
        family = nbinom2)

#### emmeans ####
library(emmeans)

emm <- emmeans(full, ~ Fasting.state | cluster_zone.ID)

# BH (false discovery rate control across all contrasts)
contrast_results_BH <- contrast(emm, method = "pairwise", adjust = "BH")
summary(contrast_results_BH)

Contrasts_BH <- data.frame(contrast_results_BH)
head(Contrasts_BH)
dim(Contrasts_BH)
length(unique(Contrasts_BH$cluster_zone.ID))

sig.BH <- Contrasts_BH[Contrasts_BH$p.value <0.05,]
dim(sig.BH)
head(sig.BH)
length(unique(sig.BH$cluster_zone.ID))
# sig.BH[sig.BH$cluster_zone.ID == "1_in_pot1_zone",]

sig.cluster_zones <- unique(sig.BH$cluster_zone.ID)
length(sig.cluster_zones)

Pot_sig = datain[datain$cluster_zone.ID %in% sig.cluster_zones,]
dim(Pot_sig)


library(dplyr)

Pot_sig_summary <- Pot_sig %>%
  group_by(Fasting.state, cluster.ID, zone.ID, cluster_zone.ID) %>%
  summarise(total_counts = sum(cluster.counts, na.rm = TRUE)) %>%
  ungroup()

Pot_sig_summary <- Pot_sig %>%
  group_by(Fasting.state, cluster.ID, zone.ID, cluster_zone.ID) %>%
  summarise(
    total_counts = sum(cluster.counts, na.rm = TRUE),
    n_mice = n_distinct(Mouse.ID),  # 👈 number of unique mice
    .groups = "drop"
  )

# View result
head(Pot_sig_summary)
print(Pot_sig_summary,n=Inf)

Pot_sig_summary$total_counts = as.numeric(Pot_sig_summary$total_counts)

Pot_sig_summary$mean_counts = Pot_sig_summary$total_counts/Pot_sig_summary$n_mice

# pivot wide
library(dplyr)
library(tidyr)

Pot_sig_wide <- Pot_sig_summary %>%
  dplyr::select(Fasting.state, cluster_zone.ID, mean_counts) %>%
  pivot_wider(
    names_from = Fasting.state,
    values_from = mean_counts,
    values_fill = 0
  )

head(Pot_sig_wide)
dim(Pot_sig_wide)
colnames(Pot_sig_wide) = c("cluster_zone.ID","Fast24hr","Fast72hr","Refed1week","Refed12hr","Fed")

# Create numeric matrix with row names
heatmap_matrix <- data.frame(Pot_sig_wide)
x <- heatmap_matrix$cluster_zone.ID
num <- str_extract(x, "^[0-9]+")
heatmap_matrix$Cluster = num
heatmap_matrix

setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/FFR_PoseByLocationHeatmaps")
write.table(heatmap_matrix, file="FFR_Exploration_Pot4_heatmapMatrix.txt",sep="\t")


### read all saved heatmap data #####

P1 <- read.delim("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/FFR_PoseByLocationHeatmaps/FFR_Foraging_Pot1_heatmapMatrix.txt")

P2 <- read.delim("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/FFR_PoseByLocationHeatmaps/FFR_Foraging_Pot2_heatmapMatrix.txt")

P3 <- read.delim("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/FFR_PoseByLocationHeatmaps/FFR_Foraging_Pot3_heatmapMatrix.txt")

P4 <- read.delim("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/FFR_PoseByLocationHeatmaps/FFR_Foraging_Pot4_heatmapMatrix.txt")

PT <- read.delim("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/FFR_PoseByLocationHeatmaps/FFR_Foraging_TunnelZone_heatmapMatrix.txt")

Dexp <- rbind(P1,P2,P3,P4,PT)

dim(Dexp)
head(Dexp)

Dexp$HighExpression <- NA
df <- Dexp
# example: df is your data.frame
cols <- c("Fast24hr", "Fast72hr", "Refed1week", "Refed12hr", "Fed")

# make numeric matrix and treat NA as -Inf so they never win
vals <- as.matrix(df[ , cols])
vals[is.na(vals)] <- -Inf

# find index of the max per row
idx <- max.col(vals, ties.method = "first")   # choose first in ties

# map to column names and then to categories
max_col <- colnames(vals)[idx]

df$HighExpression <- ifelse(max_col == "Fed", "Fed",
                      ifelse(max_col %in% c("Fast24hr", "Fast72hr"), "Fasted", "Refed"))
                      
df$Zone <- sub("^[0-9]+_in_(.*)_zone$", "\\1", df$cluster_zone.ID)


matrix_df <- df %>%
  select(Cluster, Zone, HighExpression) %>%   # keep only the columns you want
  distinct() %>%                              # ensure no accidental duplicates
  pivot_wider(
    names_from = Zone,
    values_from = HighExpression
  )
  
df_matrix <- data.frame(matrix_df)  

df_matrix <- df_matrix %>%
  mutate(Cluster = as.numeric(Cluster)) %>%
  arrange(Cluster)

library(ggplot2)
library(dplyr)
library(tidyr)
library(forcats)

df_long <- df_matrix %>%
  pivot_longer(cols = -Cluster, names_to = "Zone", values_to = "HighExpression")

# Order clusters 0 → 20 but flip so 0 appears at the top
df_long$Cluster <- factor(df_long$Cluster, levels = 0:20)
df_long$Cluster <- fct_rev(df_long$Cluster)

ggplot(df_long, aes(x = Zone, y = Cluster, fill = HighExpression)) +
  geom_tile(color = "white") +
  geom_text(aes(label = HighExpression), size = 3) +
  scale_fill_manual(
    values = c(
      "Fasted" = "#1f78b4",
      "Fed" = "#bb7115",
      "Refed" = "#003c22"
    ),
    na.value = "grey90"
  ) +
  scale_y_discrete() +
  theme_minimal(base_size = 14) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid = element_blank()
  )

### plot the data with ordering according to high expression ###

# create numeric encoding (you can choose any mapping)
encode <- c("Fasted" = 1, "Fed" = 2, "Refed" = 3)

df_encoded <- df_matrix
df_encoded[,-1] <- lapply(df_encoded[,-1], function(x) encode[x])

# convert to matrix for clustering
mat <- as.matrix(df_encoded[,-1])

# treat NA as a new category (e.g., 0)
mat[is.na(mat)] <- 0

# compute distance (euclidean works fine here)
d <- dist(mat)

# cluster
hc <- hclust(d, method = "complete")

# extract cluster order
cluster_order <- df_encoded$Cluster[hc$order]

df_long <- df_matrix %>%
  pivot_longer(cols = -Cluster, names_to = "Zone", values_to = "HighExpression")

df_long$Cluster <- factor(df_long$Cluster, levels = cluster_order)

ggplot(df_long, aes(x = Zone, y = Cluster, fill = HighExpression)) +
  geom_tile(color = "white") +
  geom_text(aes(label = HighExpression), size = 3) +
  scale_fill_manual(
    values = c("Fasted" = "#1f78b4", "Fed" = "#bb7115", "Refed" = "#003c22"),
    na.value = "grey90"
  ) +
  scale_y_discrete() +
  theme_minimal(base_size = 14) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid = element_blank()
  )









