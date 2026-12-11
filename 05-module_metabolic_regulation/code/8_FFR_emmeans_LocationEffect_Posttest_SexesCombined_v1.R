setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/LocationEffect")
###########################
#Post Tests to Find Locations that differ by Genotype
###########################
# Fit the full model


# use data from Main Effect of Location GLM
model0 <- glm(logCumTime ~ Sex+Location+State+Sex:Location+State:Sex+Location:State, family="gaussian", data= data1)


# # for data separated by sex
# model0 <- glm(logCumTime ~ Location+State+Location:State, family="gaussian", data= data1)

# Load emmeans
library(emmeans)

# Compute estimated marginal means (EMMs)
emms <- emmeans(model0, ~ State | Location)
# ?emmeans
# head(data)

# Perform pairwise comparisons of conditions within each cell type
pairwise_comparisons <- contrast(emms, method = "pairwise", adjust = "BH")

# View the results
posttest.results <- summary(pairwise_comparisons)
posttest.results

#Write Posttest Results to file
sink("FFR_SexesCombined_emmeansResults_Foraging.txt") # Open the file for writing
print(posttest.results) # write the output to the file
sink() # Close the file



