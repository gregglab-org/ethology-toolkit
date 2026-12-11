rm(list=ls())


library(dplyr)
library(broom)
library(lme4)
library(AER) #dispersion test
library(MASS) #negative binomial
setwd('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/SigModules')

# Read data
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_IndividualModuleExpression.RData')
head(data)


# SELECT FORAGING PHASE
data_foraging <- data[data$phase=="Foraging",]
head(data_foraging)

data_exploration <- data[data$phase=="Exploration",]
head(data_exploration)


# NUMBER OF MICE PER STATE
head(data_foraging)
# sex
mice_table1 <- data_foraging %>%
  distinct(mouse, state, sex) %>%  # Get unique mice entries
  group_by(state, sex) %>%
  summarise(count=n(), .groups = 'drop')

print(mice_table1)
sum(mice_table1$count)

df = data

# Find Mouse.IDs with conflicting Sex or State values
conflicts <- df %>%
  group_by(mouse) %>%
  summarise(n_sex = n_distinct(state)) %>% # or sex
  filter(n_sex > 1)
  
  # Show the actual rows for those IDs
df_conflicts <- df %>% filter(mouse %in% conflicts$mouse)
df_conflicts

# male + female
mice_table2 <- data_foraging %>%
  distinct(mouse, state, sex) %>%  # Get unique mice entries
  group_by(state) %>%
  summarise(count = n(), .groups = 'drop')

print(mice_table2)
sum(mice_table2$count)

##### Number of Modules (39 modules in total + 1 nM clusters)
length(unique(data_foraging$Module))
length(data_foraging$Module) / length(unique(data_foraging$mouse)) #average per mouse (40)

##### Number of Excursions (the n of the study (number of samples); we sample excursions from the mice - XXXX total excursions)
#Foraging (2866 excursions)
sum(data_foraging$Freq) #add all of the excursions expressed (2782)
sum(data_foraging$Freq) / length(unique(data_foraging$mouse)) #average per mouse (29.59)
# Exploration (3047 excursions)
sum(data_exploration$Freq) #add all of the excursions expressed (3002)
nrow(data_exploration) / length(unique(data_foraging$mouse)) #average per mouse 40


####---- GLM Hypothesis Testing that Genotype Effects Interact ----############
# with Module Expression
### Alun Reviewed and Approved approach
###############################################################################
### Test Module:Geno interaction - Poisson Model
# Full model includes all two-way, three-way, and four-way interactions between ageGroup, sex, Module, and geno
# Reduced model removes the Module:geno interaction but keeps all other interactions

##################
# # Foraging Phase
# head(data_foraging)
# glm_full_inter <- glm(Freq ~  state * sex * Module,
                      # family = poisson, data = data_foraging)

# glm_reduced_inter <- glm(Freq ~ (state * sex) + Module,
                         # family = poisson, data = data_foraging)

# anova(glm_reduced_inter, glm_full_inter, test = "Chisq")
# summary(glm_full_inter)
# summary(glm_full_inter)$coefficients

# # Mixed Model
# glm_full_inter <- glm(Freq ~  state * sex * Module + (1|mouse),
                      # family = poisson, data = data_foraging)

# glm_reduced_inter <- glm(Freq ~ (state*sex) + Module + (1|mouse),
                         # family = poisson, data = data_foraging)

# anova(glm_reduced_inter, glm_full_inter, test = "Chisq")

# ##### MODEL CHECKS ######
# # Check AIC
# AIC(glm_full_inter, glm_reduced_inter)
# # Dispersion
# dispersiontest(glm_full_inter)

# # > AIC(glm_full_inter, glm_reduced_inter)
                   # # df      AIC
# # glm_full_inter    400 5950.291
# # glm_reduced_inter  49 6660.479
# # > # Dispersion
# # > dispersiontest(glm_full_inter)

	# # Overdispersion test

# # data:  glm_full_inter
# # z = 4.4412, p-value = 4.473e-06
# # alternative hypothesis: true dispersion is greater than 1
# # sample estimates:
# # dispersion 
  # # 1.153529 


############ TRY the same model using negative binimial ##########
library(MASS)


# This model tests: “Does the effect of state and sex on Freq vary across Modules?”

head(data_foraging)
glm_full_inter.E <- glm.nb(Freq ~  sex + state * Module,
                      data = data_foraging)

glm_reduced_inter.E <- glm.nb(Freq ~ sex + state + Module,
                          data = data_foraging)

anova(glm_reduced_inter.E, glm_full_inter.E, test = "Chisq")
summary(glm_full_inter.E)
summary(glm_full_inter.E)$coefficients

# Response: Freq
# Likelihood ratio tests of Negative Binomial Models

# Response: Freq
                 # Model     theta Resid. df    2 x log-lik.   Test    df LR stat. Pr(Chi)
# 1 sex + state + Module 0.7956835      3715       -6072.231                              
# 2 sex + state * Module 2.4835162      3559       -5264.347 1 vs 2   156 807.8848       0
########################

# write out results of glm
lrt_results <- anova(glm_reduced_inter.E, glm_full_inter.E, test = "Chisq")
model_summary <- summary(glm_full_inter.E)
setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/SigModules/SigModules_combinedSexes")
write.table(lrt_results, file="LRTresults_FORAGING_state_module_interaction_combinedSexes.txt", sep="\t", quote=F)
save(model_summary, file="modelSummary_FORAGING_state_module_interaction_combinedSexes.RData")



####################
# Exploration Phase
head(data_exploration)
glm_full_inter.E <- glm.nb(Freq ~  sex + state * Module,
                      data = data_exploration)

glm_reduced_inter.E <- glm.nb(Freq ~ sex + state + Module,
                          data = data_exploration)

anova(glm_reduced_inter.E, glm_full_inter.E, test = "Chisq")
summary(glm_full_inter.E)
summary(glm_full_inter.E)$coefficients

# Likelihood ratio tests of Negative Binomial Models

# Response: Freq
                 # Model    theta Resid. df    2 x log-lik.   Test    df LR stat. Pr(Chi)
# 1 sex + state + Module 1.222050      3715       -6216.095                              
# 2 sex + state * Module 6.564055      3559       -5286.095 1 vs 2   156 930.0007       0


# > AIC(glm_full_inter.E, glm_reduced_inter.E)
                     # df      AIC
# glm_full_inter.E    202 5690.095
# glm_reduced_inter.E  46 6308.095
############################
# write out results of glm
lrt_results.E <- anova(glm_full_inter.E, glm_reduced_inter.E, test = "Chisq")
model_summary.E <- summary(glm_full_inter.E)
write.table(lrt_results.E, file="LRTresults_EXPLORATION_state_module_interaction_combinedSexes.txt", sep="\t", quote=F)
save(model_summary.E, file="modelSummary_EXPLORATION_state_module_interaction_combinedSexes.RData")



###########---------------------------------------------######################
##### EMMEANS TO IDENTIFY SIGNIFICANTLY AFFECTED MODULES
##############################################################################
library(emmeans)

# Fit the full model

glm_full_inter <- glm.nb(Freq ~  sex + state * Module,
                      data = data_foraging)          # adjust the dataset to use             
                       
##### all interaction effects
# Obtain estimated marginal means, including all interactions
emm <- emmeans(glm_full_inter, ~ state * Module)
# Test for pairwise comparisons within each Module, ageGroup, and sex
interaction_contrasts <- contrast(emm, method = "pairwise", by = c("Module"))
# Display results with multiple testing correction
results <- summary(interaction_contrasts, adjust = "fdr")
head(results)
results[results$p.value<0.05,]

results.out <- results
colnames(results.out) <- c("contrast", "Module", "estimate", "SE",  "df",  "z.ratio","fdr")
write.table(results,file="emmeans_glm.bn_FORAGING_allInteractions_allData_SexesCombines.txt",sep="\t")


######### PLOTS #####################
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
colnames(contrast_df_sig.out) <- c("contrast", "Module", "estimate", "SE",  "df",  "z.ratio","fdr", "significant")
write.table(contrast_df_sig.out, file="emmeans_signOnly_state_Module_Interaction_sigModules_ForagingPhase_CombinedSexes.txt", sep="\t", quote = F)

quartz()
# Plot only significant modules
pd = position_dodge(0.8)
ggplot(contrast_df_sig, aes(x = Module, y = estimate,color=contrast)) +
  geom_point(size = 3,position=pd) +
  geom_errorbar(aes(ymin = estimate - SE, ymax = estimate + SE), width = 0.1, position=pd) +
  theme_minimal() +
  labs(y = "Metabolic State Contrast (state Difference in Means)", x = "Module",
       title = "Significant (fdr < 0.05) Pairwise State Comparisons by Module") +
  geom_hline(yintercept = 0, linetype = "dashed")

###########################################################################
################## EMMEANS and PLOTS for EXPLORATION Phase ################

# to avoid missing comparisons due to 0 counts for one state add "1" to each frequency
# for plotting purposes use the raw data without the added 1.

# Fit the full model
glm_full_inter <- glm.nb(Freq ~  sex + state * Module,
                       data = data_exploration) #adjust dataset to use
                       
                       
##### all interaction effects
# Obtain estimated marginal means, including all interactions
emm <- emmeans(glm_full_inter, ~ state * Module)
# Test for pairwise comparisons within each Module, ageGroup, and sex
interaction_contrasts <- contrast(emm, method = "pairwise", by = c("Module"))
# Display results with multiple testing correction
results <- summary(interaction_contrasts, adjust = "fdr")
head(results)
results[results$p.value<0.05,]

results.out <- results
colnames(results.out) <- c("contrast", "Module", "estimate", "SE",  "df",  "z.ratio","fdr")
write.table(results,file="emmeans_glm.bn_Exploration_allInteractions_SexesCombined.txt",sep="\t")


######### PLOTS #####################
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
colnames(contrast_df_sig.out) <- c("contrast", "Module", "estimate", "SE",  "df",  "z.ratio","fdr", "significant")
write.table(contrast_df_sig.out, file="emmeans_signOnly_state_Module_Interaction_sigModules_ExplorationPhase_SexesCombined.txt", sep="\t", quote = F)

quartz()
# Plot only significant modules
pd = position_dodge(0.8)
ggplot(contrast_df_sig, aes(x = Module, y = estimate,color=contrast)) +
  geom_point(size = 3,position=pd) +
  geom_errorbar(aes(ymin = estimate - SE, ymax = estimate + SE), width = 0.1, position=pd) +
  theme_minimal() +
  labs(y = "Metabolic State Contrast (state Difference in Means)", x = "Module",
       title = "Significant (fdr < 0.05) Pairwise State Comparisons by Module") +
  geom_hline(yintercept = 0, linetype = "dashed")







################
### Plot DATA FOR SPECIFIC Modules

# Convert emmeans results to a data frame
emm_df <- as.data.frame(emm)

# PLOT OF WT-HOM PAIRWISE CONTRASTS
# Convert contrasts to data frame
contrast_df <- as.data.frame(results)
head(contrast_df)

# Specify the modules you want to keep
selected_modules <- c(2,5,7,11,21,32,46,57)

# Mark select comparisons
contrast_df <- contrast_df %>%
  mutate(Module %in% selected_modules)
head(contrast_df)

# Filter the data to include only selected modules
contrast_df_select <- contrast_df %>% 
  filter(Module %in% selected_modules)

# Plot only select modules
ggplot(contrast_df_select, aes(x = Module, y = estimate)) +
  geom_point(size = 3, color = "red") +
  geom_errorbar(aes(ymin = estimate - SE, ymax = estimate + SE), width = 0.2, color = "red") +
  facet_wrap(~ ageGroup) +
  theme_minimal() +
  labs(y = "Genotype Contrast (HOM - WT Difference in Means)", x = "Module",
       title = "Significant (fdr < 0.05) Pairwise Genotype Comparisons by Module and Age Group") +
  geom_hline(yintercept = 0, linetype = "dashed")

