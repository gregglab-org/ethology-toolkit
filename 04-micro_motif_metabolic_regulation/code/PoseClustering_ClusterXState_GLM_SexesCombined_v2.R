
Clustering <- read.csv(file="~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/MouseTrackingModels/pose_clustering_3frames/cluster_count_dataframes/clustering_21.csv")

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


library(dplyr)

df = Clustering

# Find Mouse.IDs with conflicting Sex values
conflicts <- df %>%
  group_by(Mouse.ID) %>%
  summarise(n_sex = n_distinct(Sex)) %>%
  filter(n_sex > 1)

# Show the actual rows for those IDs
df_conflicts <- df %>% filter(Mouse.ID %in% conflicts$Mouse.ID)

df_conflicts


# remove Mouse.ID 3 because mouse did not appear during Exploration phase

#Clustering[Clustering$Mouse.ID == 3,]
Clustering = Clustering[!Clustering$Mouse.ID == 3,]
Clustering = Clustering[!Clustering$Mouse.ID == 11,]

length(unique(Clustering$Mouse.ID))

# Make cluster.ID and Fasting.state a factor
Clustering$cluster.ID <- as.factor(Clustering$cluster.ID)
class(Clustering$cluster.ID)

Clustering$Fasting.state <- factor(Clustering$Fasting.state)
class(Clustering$Fasting.state)

# Clustering$Mouse.ID <- as.factor(Clustering$Mouse.ID)
# class(Clustering$Mouse.ID)



# Remove cluster -1 (mice not present)
Clustering = Clustering[!Clustering$cluster.ID == -1,]

# SELECT PHASE

data_phase <- Clustering[Clustering$Phase=="Exploration",]
head(data_phase)



library(glmmTMB)

glm_full_inter <- glmmTMB(cluster.counts ~  Sex + Fasting.state * cluster.ID + (1|Mouse.ID),
                      family = nbinom2, data = data_phase)

glm_reduced_inter <- glmmTMB(cluster.counts ~ Sex + Fasting.state + cluster.ID + (1|Mouse.ID),
                         family = nbinom2, data = data_phase)

anova(glm_reduced_inter, glm_full_inter, test = "Chisq")


performance::check_overdispersion(glm_full_inter)
# result shows underdispersion, pvalues are potentially too conservative

emm <- emmeans(glm_full_inter, ~  Fasting.state * cluster.ID,
                      data = data_phase)
# Test for pairwise comparisons within each Fasting.state and sex
interaction_contrasts <- contrast(emm, method = "pairwise", by = c("cluster.ID"))
# Display results with multiple testing correction
results <- summary(interaction_contrasts, adjust = "fdr")
head(results)
sig.res = results[results$p.value<0.05,]

length(unique(sig.res$cluster.ID)) #Foraging : 18 (0  1  2  3  4  5  6  7  8  9  10 11 13 15 16 17 19 20) # Exploration: 21

setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/emmeans_state_cluster_sexCombined")
write.table(results,file="FFR_emmeans_glmmTMB_EXPLORATION_State_Cluster_male&female.txt",sep="\t")


library(ggplot2)

# Convert emmeans results to a data frame
emm_df <- as.data.frame(emm)

# PLOT OF WT-HOM PAIRWISE CONTRASTS
# Convert contrasts to data frame
contrast_df <- as.data.frame(results)

# Mark significant comparisons
contrast_df <- contrast_df %>%
  mutate(significant = p.value < 0.05)

# Filter the data to include only significant modules
contrast_df_sig <- contrast_df %>% 
  filter(significant)

head(contrast_df_sig)

#write file
contrast_df_sig.out <- contrast_df_sig
colnames(contrast_df_sig.out) <- c("contrast", "cluster.ID", "estimate", "SE",  "df",  "z.ratio","fdr", "significant")
write.table(contrast_df_sig.out, file="emmeans_signOnly_state_cluster.ID_Interaction_sigModules_Exploration_male&female.txt", sep="\t", quote = F)

quartz()
# Plot only significant modules
pd = position_dodge(0.8)
ggplot(contrast_df_sig, aes(x = cluster.ID, y = estimate,color=contrast)) +
  geom_point(size = 3,position=pd) +
  geom_errorbar(aes(ymin = estimate - SE, ymax = estimate + SE), width = 0.1, position=pd) +
  theme_minimal() +
  labs(y = "Genotype Contrast (state Difference in Means)", x = "cluster.ID",
       title = "Significant (fdr < 0.05) Pairwise State Comparisons by cluster.ID for Exploration Phase") +
  geom_hline(yintercept = 0, linetype = "dashed")

# read both emmeans sig cluster files

Exp = read.delim(file="~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/emmeans_state_cluster_sexCombined/emmeans_signOnly_state_cluster.ID_Interaction_sigModules_Exploration_male&female.txt")
unique(Exp$cluster.ID)
length(unique(Exp$cluster.ID))

For = read.delim(file="~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/PoseClustering_Dec25/emmeans_state_cluster_sexCombined/emmeans_signOnly_state_cluster.ID_Interaction_sigModules_Foraging_male&female.txt")
unique(For$cluster.ID)
length(unique(For$cluster.ID))

install.packages("gplots")
library(gplots)

A <- unique(Exp$cluster.ID)
B <- unique(For$cluster.ID)
quartz()
venn(list(A = A, B = B))

#############
# count number of motives that are up or down compared to FED


head(Exp)
Fast24_Fed <- Exp[Exp$contrast == "24hr fast - Fed",]
dim(Fast24_Fed[Fast24_Fed$estimate > 0,]) #3
dim(Fast24_Fed[Fast24_Fed$estimate < 0,]) #12

head(For)
Fast24_Fed <- For[For$contrast == "24hr fast - Fed",]
dim(Fast24_Fed[Fast24_Fed$estimate > 0,]) #3
dim(Fast24_Fed[Fast24_Fed$estimate < 0,]) #10


Fast72_Fed <- Exp[Exp$contrast == "72hr fast - Fed",]
dim(Fast72_Fed[Fast72_Fed$estimate > 0,]) #3
dim(Fast72_Fed[Fast72_Fed$estimate < 0,]) #13


Fast72_Fed <- For[For$contrast == "72hr fast - Fed",]
dim(Fast72_Fed[Fast72_Fed$estimate > 0,]) #4
dim(Fast72_Fed[Fast72_Fed$estimate < 0,]) #13


Ref12_Fed <- Exp[Exp$contrast == "(72hr fast + 12hr refeed) - Fed",]
dim(Ref12_Fed[Ref12_Fed$estimate > 0,]) #1
dim(Ref12_Fed[Ref12_Fed$estimate < 0,]) #4


Ref12_Fed <- For[For$contrast == "(72hr fast + 12hr refeed) - Fed",]
dim(Ref12_Fed[Ref12_Fed$estimate > 0,]) #2
dim(Ref12_Fed[Ref12_Fed$estimate < 0,]) #0


Ref1w_Fed <- Exp[Exp$contrast == "(72hr fast + 1 week refeed) - Fed",]
dim(Ref1w_Fed[Ref1w_Fed$estimate > 0,]) #2
dim(Ref1w_Fed[Ref1w_Fed$estimate < 0,]) #5


Ref1w_Fed <- For[For$contrast == "(72hr fast + 1 week refeed) - Fed",]
dim(Ref1w_Fed[Ref1w_Fed$estimate > 0,]) #4
dim(Ref1w_Fed[Ref1w_Fed$estimate < 0,]) #1



barplot(c(3,12,0,3,10,0,3,13,0,4,13,0,1,4,0,2,0,0,2,5,0,4,1))





