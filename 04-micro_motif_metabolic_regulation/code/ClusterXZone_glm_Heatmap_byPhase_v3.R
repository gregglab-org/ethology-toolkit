rm(list=ls())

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


library(dplyr)
library(tidyr)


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
datain = subset(Pot, Phase == "Foraging") # select Exploration or Foraging
head(datain)



# # test a cluster_zone.ID
testz = subset(datain, cluster_zone.ID == "4_in_pot2_zone")
# testz = subset(testz, Sex == "Female")

full <- glmmTMB(cluster.counts ~ Sex + Fasting.state + (1 | Mouse.ID),
        data = testz,
        family = nbinom2)

reduced <- glmmTMB(cluster.counts ~ Sex + (1 | Mouse.ID), data=testz, family=nbinom2)


######

library(dplyr)
library(purrr)
library(glmmTMB)
library(broom.mixed)  # for tidy() output if you want later

# Split data by cluster_zone.ID
data_list <- datain %>%
  group_split(cluster_zone.ID)

# Run models on each group
results <- data_list %>%
  map_df(function(df) {
    cluster_zone <- unique(df$cluster_zone.ID)

    # Try model fitting
    tryCatch({
      full <- glmmTMB(
        cluster.counts ~ Sex + Fasting.state + (1 | Mouse.ID),
        data = df,
        family = nbinom2
      )
      
      reduced <- glmmTMB(
        cluster.counts ~ Sex + (1 | Mouse.ID),
        data = df,
        family = nbinom2
      )
      
      test <- anova(reduced, full)
      
      tibble(
        cluster_zone.ID = cluster_zone,
        p.value = test$`Pr(>Chisq)`[2],
        df = test$Df[2],
        Chisq = test$Chisq[2]
      )
    },
    error = function(e) {
      tibble(
        cluster_zone.ID = cluster_zone,
        p.value = NA_real_,
        df = NA_real_,
        Chisq = NA_real_
      )
    })
  }) %>%
  mutate(p.adj = p.adjust(p.value, method = "fdr"))
  
  dim(results)
  print(results,n=Inf,)

write.table(results,file="Foraging_glmmTMB_SexXFastingState_byCluster.txt", sep="\t")


library(dplyr)
library(tidyr)
library(ggplot2)

# Keep only significant results (adjust threshold as needed)
sig_results <- results %>%
  filter(!is.na(p.adj), p.adj < 0.05)
  
 nsig_results <- results %>%
 filter(!is.na(p.adj), p.adj > 0.05)



# Split cluster_zone.ID safely
sig_results <- sig_results %>%
  separate(cluster_zone.ID,
           into = c("cluster.ID", "zone.ID"),
           sep = "_",
           extra = "merge",
           remove = FALSE)

##################

Pot_sig = datain[datain$cluster_zone.ID %in% sig_results$cluster_zone.ID,]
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

library(dplyr)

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


library(pheatmap)
library(RColorBrewer)
library(viridis)

col.pal <- viridis(11)

library(pheatmap)

# Create numeric matrix with row names
heatmap_matrix <- data.frame(Pot_sig_wide)


# Set row names to cluster_zone.ID
rownames(heatmap_matrix) <- heatmap_matrix$cluster_zone.ID

# Remove non-numeric column
heatmap_matrix <- heatmap_matrix[, -which(names(heatmap_matrix) == "cluster_zone.ID")]

# Ensure it is a numeric matrix
heatmap_matrix <- as.matrix(heatmap_matrix)
heatmap_matrix <- heatmap_matrix[, c("Fed", "Fast24hr", "Fast72hr", "Refed12hr", "Refed1week")]

head(heatmap_matrix)

# Plot heatmap
pheatmap(heatmap_matrix,
         cex = 0.8,
         scale = "row",
         breaks= c(0,0.2,0.4,0.6,0.8,1,1.2,1.4,1.6,1.8,2),
         cluster_rows = TRUE,
         cluster_cols = FALSE,
         col = col.pal,
         main = "Pot and Tunnel zone count for each metabolic state",
         cutree_rows = 1)


# plot raw data with error bars for cluster_zone.ID

library(dplyr)
library(ggplot2)

# Summarize data
Pot_summary <- datain %>%
  group_by(cluster_zone.ID, Fasting.state) %>%
  summarise(
    mean_count = mean(as.numeric(cluster.counts), na.rm = TRUE),
    sem_count = sd(as.numeric(cluster.counts), na.rm = TRUE) / sqrt(dplyr::n()),
    .groups = "drop"
  ) %>%
  mutate(
    sem_count = ifelse(is.na(sem_count), 0, sem_count)
  )

# Output folder
out_dir <- "cluster_zone_plots_pdf"
if (!dir.exists(out_dir)) dir.create(out_dir)

# Loop and save as PDF
for (cz in unique(Pot_summary$cluster_zone.ID)) {
  
  sub_df <- Pot_summary %>% filter(cluster_zone.ID == cz)
  
  p <- ggplot(sub_df, aes(x = Fasting.state, y = mean_count, fill = Fasting.state)) +
    geom_col(width = 0.7, color = "black") +
    geom_errorbar(
      aes(ymin = mean_count - sem_count, ymax = mean_count + sem_count),
      width = 0.2
    ) +
    labs(
      title = paste0("Exploration_Cluster-Zone: ", cz),
      x = "Fasting state",
      y = "Mean cluster counts ± SEM"
    ) +
    theme_minimal(base_size = 14) +
    theme(
      legend.position = "none",
      plot.title = element_text(hjust = 0.5)
    )
  
  ggsave(
    filename = file.path(out_dir, paste0("Exploration_plot_", cz, ".pdf")),
    plot = p,
    width = 5, height = 4
  )
  
  message("Saved plot for ", cz)
}




