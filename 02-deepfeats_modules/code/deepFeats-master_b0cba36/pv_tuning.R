tuneUI = fluidPage(
  titlePanel("Tune Phenovectors"),
  uiOutput("tuneBody")
)

#this method does clustering and tree cutting and returns the resuld as a list with two elements
#[["classes]] contains the cluster assignments
#[["tree"]] contains the hclust tree
hclust_dynamicCut = function(phenovectors, rv){
  cutMethod = rv$treeCutMethod
  if(cutMethod == "hybrid"){
    dsplit = as.numeric(rv$deepSplit)
  } else {
    dsplit = as.logical(rv$deepSplit)
  }
  
  dissimilarity = dist(as.matrix(phenovectors), method = "euclidean")
  clusterTree = hclust(dissimilarity, method = rv$clustMethod)
  
  clustering = cutreeDynamic(clusterTree, minClusterSize = rv$minClustSize, distM = as.matrix(dissimilarity),
                             method = cutMethod, deepSplit = dsplit, verbose = 0)
  result = list()
  result[["classes"]] = clustering
  result[["tree"]] = clusterTree
  return(result)
}

#RESPONDS TO THE USER SELECTING A DIFFERENT SCALING OPTION
#this method is responsible for removing observations with NAs and remembering which ones were removed.
#it has to save these indices in order for the choice to be toggle-able (it has to be reversable)
#because each scaling choice can result in different NA values.

#this method also finds correlations and saves the retained measures at each threshold in 
#rv$correlated_measures_at_thresholds so that the barplot can be drawn immediately

#TODO change where the NA removal happens - there are different causes of NA values.
#first observations with NAs have to be removed from the raw phenovectors, 
#otherwise those obs will create NA's in an entire column when column scaling
toggle_scaling_axis = function(input, rv){
  axis = input$scalingAxis
  if(is.null(axis)) return()
  if(axis == "row")
  {
    #perform na.omit() but remember the rows that were removed so that all data frames can be subset
    scaled_phenovectors = rv$rowNormPhenovectors
    bad_vals = rep(NA, nrow(scaled_phenovectors))
    for(r in 1:length(bad_vals))
    {
      row = as.vector(as.matrix(scaled_phenovectors[r,]))
      bad_vals[r] = any(is.na(row)) | any(is.infinite(row))
    }
    keep = which(!bad_vals)
    scaled_phenovectors = scaled_phenovectors[keep,]
    rv$rows_after_trimming_badVals = keep
    rv$scaled_phenovectors = scaled_phenovectors
  } 
  else if(axis == "col")
  {
    scaled_phenovectors = rv$colNormPhenovectors
    rv$scaled_phenovectors = scaled_phenovectors
    #reset the subset when toggling
    rv$rows_after_trimming_badVals = 1:nrow(scaled_phenovectors)
  }
  
  correlations = cor(scaled_phenovectors)
  
  thresholds = seq(from = 0.2, to = 0.95, by = 0.05)
  thresholds = c(thresholds, 0.999)
  correlated_measures_at_thresholds = list()
  
  for(t in 1:length(thresholds))
  {
    corThresh = thresholds[t]
    highlyCor = findCorrelation(correlations, cutoff = corThresh)
    correlated_measures_at_thresholds[[as.character(corThresh)]] = highlyCor
  }
  
  rv$correlated_measures_at_thresholds = correlated_measures_at_thresholds
}

#RESPONDS TO THE GENERATE CLUSTER PREVIEW BUTTON
#gets input from the UI for the thresholds to preview and the number of samples to take at each threshold
#loops over each threshold and saves the results of each clustering into the "rv$cluster_previews list.
#the list has an element for each threshold - each threshold is a list with two elements
#[["cluster_count"]] is a vector which represents the distribution of cluster counts
#[["best_example"]] is a single clustering ([["classes"]], [["tree"]], [["partition"]]) 
#which is representative of that threshold (has close to the average cluster count)
generate_threshold_cluster_preview = function(input, rv){
  
  correlated_measures_at_thresholds = rv$correlated_measures_at_thresholds
  scaled_phenovectors = rv$scaled_phenovectors
  
  thresholds = names(correlated_measures_at_thresholds)
  preview_range = input$previewThresholdsSlider
  preview_indices = thresholds >= preview_range[1] & thresholds <= preview_range[2]
  preview_measures_list = correlated_measures_at_thresholds[preview_indices]
  
  parameters_string = rv$parameters_string
  cluster_previews = rv$cluster_previews[[parameters_string]]

  withProgress(value = 0, message = "clustering", {
    
    num_partitions = input$partitionsPerThreshold
    progress_increment = length(preview_measures_list) * num_partitions
    for(t in 1:length(preview_measures_list))
    {
      for(i in 1:num_partitions)
      {
        thresh = names(preview_measures_list[t])
        #get the columns for subsetting
        #TODO store the correlated measures more intelligently
        highly_correlated_measures = preview_measures_list[[t]]
        keep_cols = setdiff(1:ncol(scaled_phenovectors), highly_correlated_measures)
        
        threshold_preview = cluster_previews[[thresh]]
        
        #create a seed that is different for each sample and threshold, 
        #but is the same each time the app is run on the same data
        seed = length(threshold_preview$cluster_counts) * t
        set.seed(seed)
        partition = sample(nrow(scaled_phenovectors), size = nrow(scaled_phenovectors) / 2)
        #use the partition and the retained measures to take a slice of the phenovectors for clustering
        filtered_phenovectors = as.matrix(scaled_phenovectors[partition, keep_cols])
        
        #perform clustering and save the results in the preview list
        incProgress(0, detail = paste("with", length(keep_cols), "measures: sample", i, "/", num_partitions))
        
        clustering = hclust_dynamicCut(filtered_phenovectors, rv)
        clustering$partition = partition
        #add the new cluster number to the results and compute a new average
        num_clusters = length(unique(clustering$classes))
        threshold_preview$cluster_counts = c(threshold_preview$cluster_counts, num_clusters)
        avg = mean(threshold_preview$cluster_counts)

        #if the current clustering is more representative than the previous best clustering
        #(closer to the average cluster count) than update the best_example
        best_example = threshold_preview$best_example
        old_diff = abs(length(unique(best_example$classes)) - avg)
        new_diff = abs(num_clusters - avg)
        if(new_diff < old_diff)
        {
          threshold_preview$best_example = clustering
        }
        #save the new results for this threshold
        cluster_previews[[thresh]] = threshold_preview
        
        incProgress(1/progress_increment)
      }
      
    }
  })
  #save the preview results
  rv$cluster_previews[[parameters_string]] = cluster_previews
}

generate_pca_cluster_preview = function(input, rv){
  #correlated_measures_at_thresholds = rv$correlated_measures_at_thresholds
  rotated_phenovectors = rv$rotated_phenovectors
  
  #thresholds = names(correlated_measures_at_thresholds)
  preview_range = input$previewPCAslider
  # preview_indices = 1:ncol(rotated_phenovectors) >= preview_range[1] & 
  #   1:ncol(rotated_phenovectors) <= preview_range[2]
  # preview_measures_list = correlated_measures_at_thresholds[preview_indices]
  
  parameters_string = rv$parameters_string
  cluster_previews = rv$cluster_previews[[parameters_string]]
  
  withProgress(value = 0, message = "clustering", {
    
    num_partitions = input$partitionsPerPC
    progress_increment = diff(preview_range) * num_partitions
    for(t in (preview_range[1]:preview_range[2]))
    {
      for(i in 1:num_partitions)
      {
        thresh = as.character(t)
        #get the columns for subsetting
        #TODO store the correlated measures more intelligently
        #highly_correlated_measures = preview_measures_list[[t]]
        #keep_cols = setdiff(1:ncol(rotated_phenovectors), highly_correlated_measures)
        keep_cols = 1:t
        
        threshold_preview = cluster_previews[[thresh]]
        
        #create a seed that is different for each sample and threshold, 
        #but is the same each time the app is run on the same data
        seed = length(threshold_preview$cluster_counts) * t
        set.seed(seed)
        partition = sample(nrow(rotated_phenovectors), size = nrow(rotated_phenovectors) / 2)
        #use the partition and the retained measures to take a slice of the phenovectors for clustering
        filtered_phenovectors = as.matrix(rotated_phenovectors[partition, keep_cols])
        
        #perform clustering and save the results in the preview list
        incProgress(0, detail = paste("with", length(keep_cols), "PCs: sample", i, "/", num_partitions))
        
        clustering = hclust_dynamicCut(filtered_phenovectors, rv)
        clustering$partition = partition
        #add the new cluster number to the results and compute a new average
        num_clusters = length(unique(clustering$classes))
        threshold_preview$cluster_counts = c(threshold_preview$cluster_counts, num_clusters)
        avg = mean(threshold_preview$cluster_counts)
        
        #if the current clustering is more representative than the previous best clustering
        #(closer to the average cluster count) than update the best_example
        best_example = threshold_preview$best_example
        old_diff = abs(length(unique(best_example$classes)) - avg)
        new_diff = abs(num_clusters - avg)
        if(new_diff < old_diff)
        {
          threshold_preview$best_example = clustering
        }
        #save the new results for this threshold
        cluster_previews[[thresh]] = threshold_preview
        
        incProgress(1/progress_increment)
      }
      
    }
  })
  #save the preview results
  rv$cluster_previews[[parameters_string]] = cluster_previews
}



#TODO integrate this
#converts the threshold slider input [0.2, 1] to the format with 0.999 instead of 1.
#used whenever the input from the slider is needed
get_threshold_from_slider = function(input){
  thresh = input$thresholdSlider
  if(is.null(thresh)) return(NULL)
  if(thresh == 1) thresh = 0.999
  thresh
}
#gets the string representing the parameters used for the permutation test
#(scaling axis + cluster settings + threshold). used to index rv$permutation_test_data
get_permutation_parameters = function(input, rv){
  
  if(rv$dim_reduction_method == 1)
  {
    threshold = as.character(get_threshold_from_slider(input))
    threshold = paste("threshold", threshold, sep = "=")
  }else
  {
    threshold = paste("keepPCs", as.character(input$keepPCslider), sep = "=")
  }
  
  parameters_string = rv$parameters_string
  parameters_string = paste(parameters_string, threshold, sep = ";")
  return(parameters_string)
}

#creates 'permutationNumber' random permutations of the (filtered) phenovectors.
#each permutation also uses random 50% partition like the previews.
#each permutation is clustered and the number of clusters is saved in
#rv$permutation_test_results, which is a list with an element for each parameter setting that is tested.
#each element is a vector representing the distribution of cluster counts using those parameters.
#the results can be accumulated over multiple runs
permutation_test = function(input, rv){
  
  filtered_phenovectors = rv$filteredpv
  permNum = input$permutationNumber
  
  #parameters_string = rv$parameters_string
  
  parameters_string = get_permutation_parameters(input, rv)
  

  permutation_test_data = rv$permutation_test_data[[parameters_string]]
  
  set.seed(131 * (length(permutation_test_data) + 1))
  
  partition_size = floor(nrow(filtered_phenovectors) / 2)
  
  test_results = rep(NA, permNum)
  withProgress(message = "clustering permuted data", value = 0, {
    for(p in 1:permNum)
    {
      incProgress(0, detail = paste("permutation", p, "/", permNum))
      #take a random 50% partition to match the previews
      partition = sample(nrow(filtered_phenovectors), size = partition_size)
      # permuted_phenovectors = matrix(sample(filtered_phenovectors[partition,], replace = TRUE), 
      #                                nrow = partition_size)
      permuted_phenovectors = permuteCol(filtered_phenovectors[partition,])
      clustering = hclust_dynamicCut(permuted_phenovectors, rv)
      classes = clustering$classes
      num_clusters = length(unique(classes))
      
      test_results[p] = num_clusters
      incProgress(1/permNum)
    }
  })
  
  rv$permutation_test_data[[parameters_string]] = c(permutation_test_data, test_results)
}

clusterSettingsDialog = function(input, rv){
  # rv$clustMethod = cl
  # rv$minClustSize = mn
  # rv$treeCutMethod = tc
  # if(tc == "hybrid"){
  #   ds = as.numeric(ds)
  # } else {
  #   ds = as.logical(ds)
  # }
  # rv$deepSplit = ds
  # rv$cluster_seed = seed
  
  
  ui = list()
  ui[["warn"]] = HTML("'Tree' method does not work yet")
  ui[["linkage"]] = renderUI({
    ch = c("ward.D", "ward.D2", "single", "complete", "average", 
           "mcquitty", "median", "centroid")
    selectInput(inputId = "clustMethod", label = "linkage method", choices = ch,
                width = 130, selected = isolate(rv$clustMethod))
  })
  ui[["min"]] = renderUI({
    numericInput(inputId = "minClustSize", label = "min cluster size", 
                 value = isolate(rv$minClustSize), min = 1, width = 130)
  })
  ui[["tree.cut"]] = renderUI({
    selectInput(inputId = "treeCutMethod", label = "tree cut method", 
                choices = c("hybrid", "tree"), width = 130,
                selected = isolate(rv$treeCutMethod))
  })
  ui[["deepsplit"]] = renderUI({
    if(!is.null(rv$treeCutMethod)){
      if(rv$treeCutMethod == "hybrid"){
        ch = 1:4
      } else {
        ch = c(TRUE, FALSE)
      }
      selectInput(inputId = "deepSplit", label = "deepSplit setting", choices = ch,
                  selected = isolate(rv$deepSplit))
    }
  })
  ui[['seed']] = renderUI({
    numericInput(inputId = 'clusterSeed', label = 'random seed', 
                 value = isolate(rv$cluster_seed), min = 0, width = 130)
  })
  return(ui)
}

#CONTAINS THE UI ELEMENTS FOR CORRELATION-BASED PRUNING
#returns a list of ui elements, including the scaling axis toggle and the slider for selecting the threshold.
#also uses the preview data to recomend a threshold
threshold_pruning_UI = function(rv){
  ui = list()
  ui[["hr"]] = hr()
  ui[["norm"]] = renderUI({
    select = rv$scaling_axis
    if(is.null(select)) select = "row"
    radioButtons(inputId = "scalingAxis", label = NULL, selected = select,
                 choices = c("use row-scaled phenovectors" = "row", "use column-scaled phenovectors" = "col"))
  })
    
  
  ui[["threshSlider"]] = renderUI({
    thresh = rv$threshold_slider_value
    if(is.null(thresh)) thresh = 0.5
    sliderInput(inputId = "thresholdSlider", label = "correlation threshold", 
                min = 0.2, max = 1, value = thresh, step = 0.05)
  })
    
  ui[["recomend"]] = renderUI({
    #use the preview data to recomend a threshold.
    #good thresholds should have a high average cluster count and a low standard dev
    parameters_string = rv$parameters_string
    cluster_preview = rv$cluster_previews[[parameters_string]]
    thresholds = names(cluster_preview)
    means = rep(NA, length(thresholds))
    devs = rep(NA, length(thresholds))
    for(t in 1:length(thresholds))
    {
      thresh = as.character(thresholds[t])
      preview = cluster_preview[[thresh]]
      counts = preview$cluster_counts
      means[t] = mean(counts)
      dev = sd(counts)
      #don't consider thresholds that don't have enough data to get a std dev
      if(!is.na(dev))
      {
        if(dev != 0)
        {
          devs[t] = dev
        }
      }
    }
    
    names(means) = thresholds
    notNA = !is.na(devs)
    means = means[notNA]
    devs = devs[notNA]
    
    scores = means / devs
    
    best = which.max(scores)
    best = names(means)[best]
    if(length(best) != 0)
    {
      HTML(paste("recomended:", best))
    }
  })
  ui
}


pca_pruning_ui = function(rv){
  ui = list()
  phenovectors = rv$colNormPhenovectors
  pca = rv$pca
  if(is.null(pca))
  {
    
    #before doing pca, remove columns that have no variance
    #this shouldn't happen
    columnVariances = apply(phenovectors, 2, var)
    if(any(columnVariances == 0))
    {
      phenovectors = phenovectors[,columnVariances != 0]
      print("removing 0 variance columns")
    }
    
    pca = prcomp(phenovectors)
    #gohere
    pnum = 100
    noise_distr = rep(NA, pnum)
    withProgress(expr = {
      for(i in 1:pnum)
      {
        perm_pv = permuteCol(phenovectors)
        perm_pca = prcomp(perm_pv)
        perm_devs = summary(perm_pca)$importance[1,]
        
        noise_distr[i] = max(perm_devs)
        
        incProgress(1/pnum)
      }
    }, value = 0, message = 'Testing significance of PCs')
    
    
    
    rv$pca = pca
    rv$rotated_phenovectors = pca$x
    rv$pca_noise_floor = noise_distr
  }
  ui[["slider"]] = renderUI({
    keep = rv$keep_pc_slider_value
    if(is.null(keep))
    {
      proportion = summary(pca)$importance[3,]
      keep = which(proportion >= 0.95)[1]
    }
    sliderInput(inputId = "keepPCslider", label = "keep prinical components",
                min = 2, max = ncol(phenovectors), step = 1, value = keep)
  })
  ui[["recommend"]] = renderUI({
    
    pcdevs = summary(pca)$importance[1,]
    noise_distr = rv$pca_noise_floor
    
    pc_pvals = rep(NA, length(pcdevs))
    for(i in 1:length(pcdevs))
    {
      more_extreme = sum(noise_distr >= pcdevs[i]) + 1
      total = length(noise_distr) + 1
      pval = more_extreme / total
      
      pc_pvals[i] = pval
    }
    
    sigpcs = which(pc_pvals <= 0.05)
    if(length(sigpcs) > 0)
    {
      HTML(paste('recommended:', max(sigpcs), 'significant PCs'))
    }
    # parameter_string = rv$parameters_string
    # previews = rv$cluster_previews[[parameter_string]]
    # 
    # thresholds = names(previews)
    # means = rep(NA, length(thresholds))
    # devs = rep(NA, length(thresholds))
    # 
    # for(t in 1:length(thresholds))
    # {
    #   thresh = thresholds[t]
    #   counts = previews[[thresh]]$cluster_counts
    #   
    #   means[t] = mean(counts)
    #   dev = sd(counts)
    #   
    #   if(!is.na(dev))
    #   {
    #     if(dev != 0)
    #     {
    #       devs[t] = dev
    #     }
    #   }
    # }
    # 
    # names(means) = thresholds
    # notNA = !is.na(devs)
    # means = means[notNA]
    # devs = devs[notNA]
    # 
    # scores = means / devs
    # 
    # best = which.max(scores)
    # best = names(means)[best]
    # if(length(best) != 0)
    # {
    #   HTML(paste("recomended: keep", best, "features"))
    # }

  })
    
  ui
}



#takes the mouse coordinates over the preview plot and finds which threshold is nearest to the mouse.
#returns NULL if the mouse is outside so that the highlight goes away
bar_under_cursor = function(mouse){
  x = mouse$x
  if(is.null(x)) return(NULL)
  return(round(x))
}

#DRAWS THE BOXPLOT FOR THE CLUSTER PREVIEW - RESPONDS TO CHANGE IN THE CLUSTER PREVIEW DATA
#draws a box around the currently selected threshold.
#also enterprets the mouse possition and highlights the threshold that the user is hovering over
cluster_preview_boxplot2 = function(input, rv){
  
  parameters_string = rv$parameters_string
  cluster_previews = rv$cluster_previews[[parameters_string]]
  if(length(cluster_previews) == 0) return()
  
  thresholds = names(rv$correlated_measures_at_thresholds)
  boxplot_data = list()
  for(t in 1:length(thresholds))
  {
    thresh = thresholds[t]
    boxplot_data[[thresh]] = 0 #set to zero if there is no preview for this threshold
    #clusterings = cluster_previews_at_thresholds[[thresh]]
    cluster_counts = cluster_previews[[thresh]]$cluster_counts
    #if(!is.null(clusterings))
    if(!is.null(cluster_counts))
    {
      #get the number of clusters from the 'clusterings' preview list.
      #each clustering in the list is also a list with [["classes"]] and [["tree"]]
      # num_clusters = lapply(clusterings, function(clustering){
      #   length(unique(clustering$classes))
      # })
      # boxplot_data[[thresh]] = unlist(num_clusters)
      
      boxplot_data[[thresh]] = cluster_counts
    }
  }
  
  thresh_input = input$thresholdSlider
  if(thresh_input == 1) thresh_input = 0.999
  selected = which(thresholds == thresh_input)
  
  
  
  par(bty = "n")
  boxplot(boxplot_data, main = "clustering preview", 
          ylab = "number of clusters", xlab = "correlation cuttoff")
  lims = par()$usr
  xmin = lims[1]
  xmax = lims[2]
  ymin = lims[3]
  ymax = lims[4]
  width = xmax - xmin
  height = ymax - ymin
  line_height = height * 0.976 + ymin
  line_floor = height * 0.025 + ymin
  
  #draw the selected box
  half_bar_width = 0.5 * width / length(thresholds)
  barmin = selected - half_bar_width
  barmax = selected + half_bar_width
  x_points = c(barmin, barmin, barmax, barmax, barmin)
  y_points = c(line_floor, line_height, line_height, line_floor, line_floor)
  lines(x = x_points, y = y_points, col = "orange", lwd = 3)
  
  bar_hover = rv$clusterPreviewHover
  mouse_hover = input$clusterPreviewHover
  #if there is no bar highlighted, highlight one if the mouse is over it
  if(is.null(bar_hover))
  {
    if(!is.null(mouse_hover))
    {
      bar_hover = bar_under_cursor(mouse_hover)
    }
  }
  else if(!is.null(mouse_hover))
  {
    bar_hover = bar_under_cursor(mouse_hover)
  }
  
  rv$clusterPreviewHover = bar_hover
  
  if(!is.null(bar_hover))
  {
    half_bar_width = 0.5 * width / length(thresholds)
    barmin = bar_hover - half_bar_width
    barmax = bar_hover + half_bar_width
    x_points = c(barmin, barmin, barmax, barmax, barmin)
    y_points = c(line_floor, line_height, line_height, line_floor, line_floor)
    lines(x = x_points, y = y_points, col = "gray", lwd = 3)
  }
  
}

cluster_preview_boxplot = function(input, rv){
  
  parameters_string = rv$parameters_string
  cluster_previews = rv$cluster_previews[[parameters_string]]
  if(length(cluster_previews) == 0) return()
  
  if(rv$dim_reduction_method == 1)
  {
    thresholds = names(rv$correlated_measures_at_thresholds)
    
    thresh_input = input$thresholdSlider
    if(thresh_input == 1) thresh_input = 0.999
    selected = which(thresholds == thresh_input)

  } else
  {
    rotated_pv = isolate(rv$rotated_phenovectors)
    thresholds = as.character(1:ncol(rotated_pv))
    
    selected = input$keepPCslider
  }
  #thresholds = names(rv$correlated_measures_at_thresholds)
  boxplot_data = list()
  for(t in 1:length(thresholds))
  {
    thresh = thresholds[t]
    boxplot_data[[thresh]] = 0 #set to zero if there is no preview for this threshold
    #clusterings = cluster_previews_at_thresholds[[thresh]]
    cluster_counts = cluster_previews[[thresh]]$cluster_counts
    #if(!is.null(clusterings))
    if(!is.null(cluster_counts))
    {
      #get the number of clusters from the 'clusterings' preview list.
      #each clustering in the list is also a list with [["classes"]] and [["tree"]]
      # num_clusters = lapply(clusterings, function(clustering){
      #   length(unique(clustering$classes))
      # })
      # boxplot_data[[thresh]] = unlist(num_clusters)
      
      boxplot_data[[thresh]] = cluster_counts
    }
  }
  
  # thresh_input = input$thresholdSlider
  # if(thresh_input == 1) thresh_input = 0.999
  # selected = which(thresholds == thresh_input)
  
  
  
  par(bty = "n")
  boxplot(boxplot_data, main = "clustering preview", 
          ylab = "number of clusters", xlab = "correlation cuttoff", outline = FALSE)
  lims = par()$usr
  xmin = lims[1]
  xmax = lims[2]
  ymin = lims[3]
  ymax = lims[4]
  width = xmax - xmin
  height = ymax - ymin
  line_height = height * 0.976 + ymin
  line_floor = height * 0.025 + ymin
  
  #draw the selected box
  half_bar_width = 0.5 * width / length(thresholds)
  barmin = selected - half_bar_width
  barmax = selected + half_bar_width
  x_points = c(barmin, barmin, barmax, barmax, barmin)
  y_points = c(line_floor, line_height, line_height, line_floor, line_floor)
  lines(x = x_points, y = y_points, col = "orange", lwd = 3)
  
  bar_hover = rv$clusterPreviewHover
  mouse_hover = input$clusterPreviewHover
  #if there is no bar highlighted, highlight one if the mouse is over it
  if(is.null(bar_hover))
  {
    if(!is.null(mouse_hover))
    {
      bar_hover = bar_under_cursor(mouse_hover)
    }
  }
  else if(!is.null(mouse_hover))
  {
    bar_hover = bar_under_cursor(mouse_hover)
  }
  
  rv$clusterPreviewHover = bar_hover
  
  if(!is.null(bar_hover))
  {
    half_bar_width = 0.5 * width / length(thresholds)
    barmin = bar_hover - half_bar_width
    barmax = bar_hover + half_bar_width
    x_points = c(barmin, barmin, barmax, barmax, barmin)
    y_points = c(line_floor, line_height, line_height, line_floor, line_floor)
    lines(x = x_points, y = y_points, col = "gray", lwd = 3)
  }
  
}



plotting_pannels_ui = function(input, rv){
  if(is.null(input$dimReduction)) return()
  if(input$dimReduction == 1)
  {
    phenovectors = rv$scaled_phenovectors
  }
  else
  {
    #since this tab appears in both the PCA and threshold UI,
    #reacting to rotated_phenovectors makes the threshold UI
    #react to changing the names of principle compenents.
    #(since this function is inside the larger renderUI function for thresholds?)
    phenovectors = isolate(rv$rotated_phenovectors)
  }
  phenovectors = as.data.frame(phenovectors)
  
  ui = list()
  ui[["choosedata"]] = fluidRow(
    column(
      width = 3,
      renderUI({
        input$randomizeAxis
        ch = colnames(phenovectors)
        rv$random_extra_axes = sample(ch, size = 2) #choose two extra axis for the pairs plot
        select = sample(ch, size = 1)
        selectInput(inputId = "randomXaxis", label = "X axis", 
                    choices = ch, selected = select, width = '100%')
      })
    ),
    column(
      width = 3,
      renderUI({
        input$randomizeAxis
        ch = colnames(phenovectors)
        select = sample(ch, size = 1)
        selectInput(inputId = "randomYaxis", label = "Y axis", 
                    choices = ch, selected = select, width = '100%')
      })
    ),
    column(
      width = 3,
      renderUI({
        input$randomizeAxis
        ch = colnames(phenovectors)
        select = sample(ch, size = 1)
        selectInput(inputId = "randomZaxis", label = "Z axis", 
                    choices = ch, selected = select, width = '100%')
      })
    ),
    column(
      width = 2,
      renderUI({
        div(
          style = "vertical-align: top; padding-top: 25px;",
          actionButton(inputId = "randomizeAxis", label = "randomize")
        )
      })
    )
  )
  ui[["3dtab"]] = fluidRow(
    column(
      width = 8,
      renderPlot(height = 600, {
        
        xax = input$randomXaxis
        yax = input$randomYaxis
        zax = input$randomZaxis
        if(is.null(xax) | is.null(yax) | is.null(zax)) return()
        
        x = phenovectors[[xax]]
        y = phenovectors[[yax]]
        z = phenovectors[[zax]]
        
        # samp = sample(length(x), size = length(x) / 3)
        # x = x[samp]
        # y = y[samp]
        # z = z[samp]
        
        
        box_type = input$scatterBoxType
        if(is.null(box_type)) box_type = "b"
        
        if(!input$plotOutliers)
        {
          sdx = sd(x)
          sdy = sd(y)
          sdz = sd(z)
          keepx = abs(x) < 3*sdx
          keepy = abs(y) < 3*sdy
          keepz = abs(z) < 3*sdz
          keep = keepx & keepy & keepz
          x = x[keep]
          y = y[keep]
          z = z[keep]
        }
        dot_size = input$dotSize3d
        par(mar = c(0,0,0,0))
        scatter3D(x,y,z, xlab = xax, ylab = yax, zlab = zax,
                  pch = 19, ticktype = "detailed",
                  colkey = FALSE, bty = box_type, col = input$tuningPlotColor, cex = dot_size,
                  theta = input$tuningTheta, phi = input$tuningPhi)
        #plot(phenovectors[,sample(ncol(phenovectors), size = 2)])
        
        # scatter3D(x,y,t, phi = phi, theta = theta, bty = input$scatterBoxType, 
        #           type = "l", lwd = line_width, colkey = FALSE, col = colors,
        #           xlim = xlims, ylim = ylims, zlim = zlims,
        #           ticktype = "detailed", zlab = "time (sec)",
        #           main = title)
      })
    ),
    column(
      width = 4, br(),
      renderUI({
        sliderInput(inputId = "tuningTheta", label = NULL, min = 0, max = 360, value = 45)
      }),
      renderUI({
        sliderInput(inputId = "tuningPhi", label = NULL, min = -90, max = 90, value = 20)
      }),
      renderUI({
        checkboxInput(inputId = "plotOutliers", label = "plot outliers")
        
      }),
      column(
        width = 6,
        renderUI({
          numericInput(inputId = "dotSize3d", label = "dot size (3D)", value = 0.15, min = 0.001, step = 0.001)
        })
      ),
      column(
        width = 6,
        renderUI({
          numericInput(inputId = "dotSizePairs", label = "dot size (pairs)", value = 0.1, min = 0.001, step = 0.001)
        })
      ),
      column(
        width = 6,
        renderUI({
          ch = c("solid","clust")
          names(ch) = c("solid", "by cluster (from preview)")
          selectInput(inputId = "tuningPlotColorType", label = "color type", choices = ch)
        })
      ),
      column(
        width = 6,
        renderUI({
          type = input$tuningPlotColorType
          if(is.null(type)) return()
          if(type == "solid")
          {
            colourInput(inputId = "tuningPlotColor", label = "color", value = "black")
          }
        })
      )
    )
  )
  ui[["2dtab"]] = fluidRow(
    column(
      width = 12,
      renderPlot(height = 700, {
        xax = input$randomXaxis
        yax = input$randomYaxis
        zax = input$randomZaxis
        extra = rv$random_extra_axes
        color_type = input$tuningPlotColorType
        
        if(is.null(xax) | is.null(yax) | is.null(zax) | is.null(extra) | is.null(color_type)) return()
        
        x = phenovectors[[xax]]
        y = phenovectors[[yax]]
        z = phenovectors[[zax]]
        u = phenovectors[[extra[1]]]
        v = phenovectors[[extra[2]]]
        
        if(color_type == "clust")
        {
          # parameters_string = rv$parameters_string
          # cluster_previews_at_thresholds = rv$cluster_previews_at_thresholds[[parameters_string]]
          # thresh = get_threshold_from_slider(input)
          # preview = cluster_previews_at_thresholds[[as.character(thresh)]]
          # clustering = preview$best_example$classes
          # 
          # clusters = unique(clustering)
          # pal = magma(length(clusters))
          # colors = pal[clustering]
          colors = input$tuningPlotColor
        }
        else
        {
          colors = input$tuningPlotColor
        }
        
        
        
        if(!input$plotOutliers)
        {
          sdx = sd(x)
          sdy = sd(y)
          sdz = sd(z)
          sdu = sd(u)
          sdv = sd(v)
          keepx = abs(x) < 3*sdx
          keepy = abs(y) < 3*sdy
          keepz = abs(z) < 3*sdz
          keepu = abs(u) < 3*sdu
          keepv = abs(v) < 3*sdv
          
          keep = keepx & keepy & keepz & keepu & keepv
          x = x[keep]
          y = y[keep]
          z = z[keep]
          u = u[keep]
          v = v[keep]
        }
        
        dot_size = input$dotSizePairs
        
        all_data = cbind(x,y,z,u,v)
        colnames(all_data) = c(xax, yax, zax, extra[1], extra[2])
        pairs(all_data, lower.panel = NULL, cex = dot_size, pch = 19, col = colors)
      })
    )
  )
  return(ui)
}


#DRAWS THE PERMUTATION TEST RESULTS FOR THE CURRENT PARAMETER SETTINGS
#also draws the cluster preview if there is one and calculates a p-value
permutation_test_histogram = function(input, rv){
  preview_parameters = rv$parameters_string
  
  
  permutation_parameters = get_permutation_parameters(input, rv)
  

  permutation_data = rv$permutation_test_data[[permutation_parameters]]
  if(is.null(permutation_data))
  {
    return()
  }
  nbreaks = ceiling(length(permutation_data) ^ (10/20))
  
  title = "Clustering With Permuted Data"
  
  #get the cluster preview data for the current parameter settings
  #get the threshold (or PCA dims) for preview data
  if(rv$dim_reduction_method == 1){
    threshold = as.character(get_threshold_from_slider(input))
  }else{
    #threshold = paste("keepPCs", as.character(input$keepPCslider), sep = "=")
    threshold = as.character(input$keepPCslider)
  }
  previews_at_thresholds = rv$cluster_previews[[preview_parameters]]
  preview = previews_at_thresholds[[threshold]]$cluster_counts
  #if there is no preview data, just plot the permutation distribution and return
  if(is.null(preview))
  {
    hist(permutation_data, main = title, ylab = "frequency", xlab = "number of clusters", breaks = nbreaks)
    return()
  }
  #otherwise plot the preview against the permuted data using red lines
  
  #get spread stats for plotting the preview 
  stats = boxplot(preview, plot = FALSE)$stats
  left = stats[1]
  q1 = stats[2]
  med = stats[3]
  q3 = stats[4]
  right = stats[5]
  
  more_extreme = sum(permutation_data <= med) + 1
  total = length(permutation_data) + 1
  pval = round(more_extreme / total, digits = 5)
  
  #call hist without plotting in order to get the breaks info
  hst = hist(permutation_data, breaks = nbreaks, plot = FALSE)
  counts = hst$counts
  mids = hst$mids
  ymax = max(counts) * 1.15
  closest_bin = which.min(abs(mids - med))
  cell_height = counts[closest_bin]
  text_ypos = cell_height * 2.3
  text_ypos = min(text_ypos, ymax) #the text doesn't have to be 2x higher than the plot
  text_ypos = max(text_ypos, ymax * 0.7) #cap the pos below
  
  #consider the difference between the observed cluster count and the center of the histogram -
  #a good x-border for the plot is twice that distance (in either direction)
  center = mids[length(mids)/2]
  dif = 1.35 * (center - med)
  xmin = min(min(mids), center - dif)
  xmax = max(max(mids) + diff(hst$breaks)[1], center - dif) #red line should be in the window
  ymax = max(ymax, text_ypos * 1.2) #raise the height if the text is high up
  
  hist(permutation_data, main = title, ylab = "frequency", xlab = "number of clusters", 
       ylim = c(0, ymax), xlim = c(xmin, xmax), breaks = nbreaks)
  lines(x = c(left, left), y = c(0, text_ypos * 0.8), col = "red", lwd = 1, lty = "dotted")
  lines(x = c(q1, q1), y = c(0, text_ypos * 0.8), col = "red", lwd = 3, lty = "dotted")
  lines(x = c(med, med), y = c(0, text_ypos * 0.8), col = "red", lwd = 4)
  lines(x = c(q3, q3), y = c(0, text_ypos * 0.8), col = "red", lwd = 3, lty = "dotted")
  lines(x = c(right, right), y = c(0, text_ypos * 0.8), col = "red", lwd = 1, lty = "dotted")
  
  txt = paste("P = ", pval, "\nobserved median cluster count of ", med, sep = "")
  text(x = med, y = text_ypos, labels = txt, col = "red")
}

##############################################
##############################################
##############################################
#downloading data and PDFs

permutation_test_pdf = function(input, rv){
  downloadHandler(
    filename = function(){
      study = input$studyName
      # threshold = as.character(get_threshold_from_slider(input))
      # threshold_param = paste("threshold", threshold, sep = "=")
      # permutation_parameters = paste(rv$parameters_string, threshold_param, sep = ";")
      permutation_parameters = get_permutation_parameters(input, rv)
      name = paste("permutation_test", permutation_parameters, sep = "~")
      if(nchar(study) > 0)
      {
        name = paste(study, name, sep = "_")
      }
      paste(name, "pdf", sep = ".")
    },
    content = function(filename)
    {
      pdf(file = filename)
      permutation_test_histogram(input, rv)
      dev.off()
    }
  )
}
permutation_data_download = function(input, rv){
  downloadHandler(
    filename = function(){
      study = input$studyName
      name = "permutation_test_data"
      if(nchar(study) > 0)
      {
        name = paste(study, name, sep = "_")
      }
      paste(name, "Rdata", sep = ".")
    },
    content = function(filename)
    {
      study = input$studyName
      permutation_data = rv$permutation_test_data
      save(permutation_data, file = filename)
    }
  )
}
download_preview_data = function(input, rv){
  downloadHandler(
    filename = function(){
      study = input$studyName
      name = "preview_data"
      if(nchar(study) > 0)
      {
        name = paste(study, name, sep = "_")
      }
      paste(name, "Rdata", sep = ".")
    },
    content = function(filename)
    {
      preview_data = rv$cluster_previews
      save(preview_data, file = filename)
    }
  )
}

##############################################
##############################################
##############################################



pca_loadings_ui = function(input, rv, pvtrv){
  
  if(!pvtrv$pcaDone) return(NULL)
  
  ui_list = list()
  ui_list[["hr"]] = hr()
  
  pc_choices = 1:ncol(rv$rotated_phenovectors)
  names(pc_choices) = paste("PC", pc_choices, sep = "")
  ui_list[["selectPC"]] = selectInput(inputId = "selectPCtoView", label = NULL, choices = pc_choices)
  
  ui_list[["showLoadings"]] = renderUI({
    rotation = pvtrv$pcaRotation
    pc = as.numeric(input$selectPCtoView)
    loadings = rotation[,pc]
    names(loadings) = rownames(rotation)
    loadings = sort(loadings, decreasing = TRUE)
    loadings = round(loadings, digits = 3)

    string = paste('<font color = "lightgray"> ', loadings, ' x </font><font color = "green">', names(loadings), '</font>')
    string = paste(string, collapse = '<font color = "lightgray"> + </font>')
    HTML(string)
  })
  ui_list[["hr"]] = hr()
  ui_list[["br1"]] = br()
  ui_list[["br2"]] = br()
  ui_list[["br3"]] = br()
  ui_list[["br4"]] = br()
  ui_list[["br5"]] = br()
  
  ui_list
  
}

#responds to the threshold slider and the scaling axis toggle.
#responsible for setting the correct 'filtered phenovectors' used by the rest of the app
update_threshold_slider = function(input, rv){
  scaled_phenovectors = rv$scaled_phenovectors
  if(is.null(scaled_phenovectors)) return()
  thresh = get_threshold_from_slider(input)
  correlated_measures_at_thresholds = rv$correlated_measures_at_thresholds
  highly_cor = correlated_measures_at_thresholds[[as.character(thresh)]]
  keep_cols = setdiff(1:ncol(scaled_phenovectors), highly_cor)
  rv$threshold_slider_value = input$thresholdSlider
  rv$filteredpv = scaled_phenovectors[,keep_cols]
  rv$pruned = TRUE
}

update_pc_slider = function(input, rv){
  keep = input$keepPCslider
  if(is.null(keep)) return()
  rotated = rv$rotated_phenovectors
  rotated = rotated[,1:keep]
  rv$keep_pc_slider_value = keep
  rv$pruned = TRUE
  rv$filteredpv = rotated
}





tuneServer = function(input, output, session, rv){
  
  pvtrv = reactiveValues(
    pvfilters = list(),
    threshMeasures = NULL,
    threshClusters = NULL,
    threshRetained = list(),
    thresholds = NULL,
    threshChoice = 0,
    permData = NULL,
    corFound = FALSE,
    pcaDone = FALSE,
    previewPlotClicked = 0
  )
  
  
  # observeEvent(input$pcaButton, {
  #   trimPCA(rv, pvtrv)
  # })
  
  
  #DISCARD LESS INFORMATIVE PCs. RESPONDS TO SLIDER
  # observeEvent(input$keepDimsSlider, {
  #   print("pca slider used")
  #   keep = input$keepDimsSlider
  #   if(is.null(keep)) return()
  #   
  #   #TODO this is wrong, include the rotation
  #   rv$filteredpv = rv$rotated_phenovectors[,1:keep]
  #   colnames(rv$filteredpv) = paste("PC", 1:keep, sep = "")
  #   rv$pruned = TRUE
  # })
  
  
  
  
  #EVENT OBSERVERS ---------------------------------
  ###################################################
  ###################################################
  ###################################################
  
  observeEvent(input$saveButton4, {
    disable("saveButton4")
    rv$save_app_data(rv)
    enable("saveButton4")
  })
  
  observeEvent(input$tuningNext, {
    updateNavbarPage(session, inputId = "stages", selected = "Modules")
  })
  
  #observe when the user changes the choice of column scaling vs row scaling.
  #prepare the appropriate data matrix (remove na's or cols with no variance, etc)
  #without erasing any raw data, so that the option is toggle-able.
  #compute the correlations between measurements and the indices to prune at each threshold
  observeEvent(input$scalingAxis, {
    toggle_scaling_axis(input, rv)
    update_threshold_slider(input, rv)
  })
  
  #ALLOW USER TO CHANGE CLUSTER SETTINGS
  #reacts to changes in the settings dialog and sets variables in rv
  observe({
    cl = input$clustMethod
    mn = input$minClustSize
    tc = input$treeCutMethod
    ds = input$deepSplit
    seed = input$clusterSeed
    
    if(!any(is.null(c(cl, mn, tc, ds)))){
      rv$clustMethod = cl
      rv$minClustSize = mn
      rv$treeCutMethod = tc
      if(tc == "hybrid"){
        ds = as.numeric(ds)
      } else {
        ds = as.logical(ds)
      }
      rv$deepSplit = ds
      rv$cluster_seed = seed
    }
  })
  #opens the dialog when the button is pressed
  observeEvent(input$clusterSettings, {
    showModal(modalDialog(
      clusterSettingsDialog(input, rv)
    ))
  })
  
  #REACT TO A CHANGE IN PARAMETER SETTINGS
  #creates a string representing the current parameter settings which is used to organize preview data.
  #preview plots react to the string
  observe({
    dim_reduction = rv$dim_reduction_method
    
    cl = rv$clustMethod
    mn = rv$minClustSize
    tc = rv$treeCutMethod
    ds = rv$deepSplit
    #seed = rv$cluster_seed
    
    cluster_settings = c(cl, mn, tc, ds)#, seed)
    cl_settings_names = c("clust_method", "min_size", "treecut", "deepsplit")#, "seed")
    cluster_settings = paste(cl_settings_names, cluster_settings, sep = "=")
    
    if(is.null(dim_reduction)) return()
    if(dim_reduction == 1)
    {
      
      
      axis = input$scalingAxis
      axis = paste("scaling_axis", axis, sep = "=")
      dim_reduction = "dim_reduction=thresholds"
    
      other_settings = c(dim_reduction, axis)
      # namess = c("scaling_axis", "clust_method", "min_size", "treecut", "deepsplit")
      # settings = c(axis, cl, mn, tc, ds)
      # string = paste(namess, settings, sep = "=")
      # string = c("dimRed=thresholds", string)
      # string = paste(string, collapse = ";")
      # rv$parameters_string = string
    } else 
    {
      pca_slider = input$keepPCslider
      other_settings = "dim_reduction=pca"
    }
    
    rv$parameters_string = paste(c(other_settings, cluster_settings), collapse = ";")
    print(rv$parameters_string)
    
    
    
  })
  
  #save the user's choice of dim reduction for reloading the app
  observeEvent(input$dimReduction, {
    rv$dim_reduction_method = input$dimReduction
  })
  #save the user's choice of scaling axis for reloading the app
  observeEvent(input$scalingAxis, {
    rv$scaling_axis = input$scalingAxis
  })
  
  observeEvent(input$thresholdSlider, {
    update_threshold_slider(input, rv)
  })
  
  observeEvent(input$keepPCslider, {
    update_pc_slider(input, rv)
  })
  
  observeEvent(input$generateThresholdClusterPreview, {
    disable("generateThresholdClusterPreview")
    generate_threshold_cluster_preview(input, rv)
    enable("generateThresholdClusterPreview")
  })
  
  observeEvent(input$generatePCAclusterPreview, {
    disable("generatePCAclusterPreview")
    generate_pca_cluster_preview(input, rv)
    enable("generatePCAclusterPreview")
  })
  

  observeEvent(input$permutationButton, {
    disable("permutationButton")
    permutation_test(input, rv)
    enable("permutationButton")
    print("switching tabs to perm tests")
    updateTabsetPanel(session, inputId = "pvtTabset", selected = "permutation tests")
  })
  
  #responds to the user changin the name of a principle componenet
  observeEvent(input$prinCompName, {
    comp = as.numeric(input$selectPrinComp)
    rotated = rv$rotated_phenovectors
    col_names = colnames(rotated)

    new_name = input$prinCompName
    if(new_name == "")
    {
      col_names[comp] = paste("PC", comp, sep = "")
    }
    else
    {
      col_names[comp] = paste("PC", comp, " (", input$prinCompName, ")", sep = "")
    }

    colnames(rotated) = col_names
    #change the names of filteredpv if it already exists
    update_pc_slider(input, rv)
    old_names = colnames(rv$centroids)
    if(!is.null(old_names))
    {
      #set new names for the data in later stages.
      #make sure that it's PCA data to avoid overwriting wrong data
      with_pca = grep("PC",old_names)
      if(length(with_pca) == length(old_names))
      {
        centroids = rv$centroids
        phenovectors = rv$grouped_phenovectors
        colnames(centroids) = colnames(phenovectors) = col_names[1:ncol(centroids)]

        rv$centroids = centroids
        rv$grouped_phenovectors = phenovectors
      }
    }

    rv$rotated_phenovectors = rotated
  })
  
  #responds to the user clicking the preview plot -
  #tells the app which threshold was clicked and selects the 'clustering' tab to show t-SNE
  observeEvent(input$clusterPreviewClick, {
    plot_click = input$clusterPreviewClick
    if(!is.null(plot_click))
    {
      pvtrv$preview_bar_clicked = bar_under_cursor(plot_click)
      print("switching tabs to clustering")
      updateTabsetPanel(session, inputId = "previewTabset", selected = "clustering")
    }
  })
  
  output$clusterPreviewBoxplots = renderPlot(height = 300, {
    cluster_preview_boxplot(input, rv)
  })
  
  #DOWNLOAD HANDLERS
  ###################################################
  ###################################################
  output$previewData = download_preview_data(input, rv)
  output$permutationPDF = permutation_test_pdf(input, rv)
  output$permutationData = permutation_data_download(input, rv)
  ###################################################
  ###################################################

  
   
  
  
  #MAIN UI BODY FOR THE TUNING STAGE 
  ###################################################
  ###################################################
  ###################################################
  output$tuneBody = renderUI({
    if(!rv$pvFound){
      h6("build phenovectors first")
    } else {
      sidebarLayout(
        sidebarPanel(
          width = 3,
          #BUTTON FOR OPENING CLUSTER SETTINGS DIALOG, and text showing cluster settings
          actionButton(inputId = "clusterSettings", label = "cluster settings", icon = icon("cog")),
          renderUI({
            HTML(paste("link: ", rv$clustMethod, ", ",
                       "min: ", rv$minClustSize, ", ",
                       "cut: ", rv$treeCutMethod, ", ",
                       "split: ", rv$deepSplit, ', ',
                       'seed: ', rv$cluster_seed, sep = "")
            )
          }),
          br(),
          #DIMENSIONALITY REDUCTION INPUT
          renderUI({
            select = rv$dim_reduction_method
            if(is.null(select)) select = character(0)
            radioButtons(inputId = "dimReduction", label = "dimensionality reduction:", 
                         choices = c("discard highly correlated measures" = 1,
                                     "principal component analysis" = 2), selected = select)
          }),
          
          #UI FOR THRESHOLD / PCA PRUNING ############################
          ############################################################
          #the UI elements that go here depend on the dimensionality reduction choice
          #this renderUI function reacts to the dim reduction choice and also selects the right tab
          renderUI({
            dimReduction = input$dimReduction
            if(length(dimReduction) == 0) return()
            if(dimReduction == 1){
              print("switching tabs to threhsolds")
              updateTabsetPanel(session, inputId = "pvtTabset", selected = "thresholds")
              threshold_pruning_UI(rv)
            } else {
              print("switching tabs to PCA")
              updateTabsetPanel(session, inputId = "pvtTabset", selected = "PCA")
              #PCApruningUI(rv, pvtrv)
              pca_pruning_ui(rv)
            }
          }),
          #PERMUTATION TESTING #######################################
          ############################################################
          #UI elements for selecting the number of permutations and running tests.
          hr(),
          renderUI({
            #make sure the user has selected a dim reduction method and 'pruned' the data
            if(!rv$pruned) return()
            
            ui = list()
            ui[["message"]] = HTML("cluster permuted data using the current parameters 
                                   (possibly very slow)")
            ui[["permnum"]] = numericInput(inputId = "permutationNumber", label = "number of permutations",
                                           value = 100, width = '100%')
            ui[["button"]] = actionButton(inputId = "permutationButton", label = "run permutation test", width = '100%')
            ui
          }), br(),
          fluidRow(
            column(
              width = 7,
              actionButton(inputId = "saveButton4", label = "save progress", 
                           style = rv$blue_button_style, icon = icon("save"))
            ),
            column(
              width = 5,
              renderUI({
                if(is.null(rv$filteredpv)) return()
                actionButton(inputId = "tuningNext", label = "next", 
                             style = rv$blue_button_style, icon = icon("step-forward"))
              })
            )
          )
        ),
        #END OF SIDEBAR PANEL ######################################
        ############################################################
        ############################################################
        ############################################################
        ############################################################
        mainPanel(
          width = 9,
          renderUI({
            #if(pvtrv$corFound | pvtrv$pcaDone){
              tabsetPanel(
                id = "pvtTabset",
                tabPanel(
                  title = "thresholds",
                  fluidRow(
                    column(
                      width = 6,
                      renderPlot(height = 300,{
                        if(is.null(input$dimReduction)) return()
                        correlated_measures_at_thresholds = rv$correlated_measures_at_thresholds
                        if(is.null(correlated_measures_at_thresholds)) return()
                        num_measures = unlist(lapply(correlated_measures_at_thresholds, length))
                        total_measures = ncol(rv$scaled_phenovectors)
                        num_measures = total_measures - num_measures
                        
                        
                        thresholds = names(num_measures)
                        #thresh_input = input$thresholdSlider
                        #pruned
                        thresh_input = get_threshold_from_slider(input)
                        if(is.null(thresh_input)) return()
                        selected = which(thresholds == thresh_input)
                        
                        preview_range = input$previewThresholdsSlider
                        preview_indices = thresholds >= preview_range[1] & thresholds <= preview_range[2]
                        
                        colors = rep("gray57", length(num_measures))
                        colors[preview_indices] = "gray70"
                        colors[selected] = "orange"
                        
                        num_retained = num_measures[selected]
                        title = paste(num_retained, "Measures Retained")
                        barplot(num_measures, col = colors, main = title, 
                                ylab = "number of measures", xlab = "correlation cuttoff")
                      })
                    ),
                    renderUI({
                      column(
                        width = 6,
                        plotOutput(height = 300, outputId = "clusterPreviewBoxplots", click = "clusterPreviewClick",
                                   hover = hoverOpts(id = "clusterPreviewHover", delay = 40, delayType = "debounce", 
                                                     clip = FALSE, nullOutside = FALSE))
                      )
                    })
                    
                  ),
                  fluidRow(
                    column(width = 1),
                    column(
                      width = 4,
                      renderUI({
                        if(is.null(rv$correlated_measures_at_thresholds)) return()
                        
                        thresh_input = input$thresholdSlider
                        range_min = max(0.2, thresh_input - 0.1)
                        range_max = min(1, thresh_input + 0.1)
                        sliderInput(inputId = "previewThresholdsSlider", label = "preview clusters at thresholds",
                                    min = 0.2, max = 1, value = c(range_min, range_max), step = 0.05, width = '100%')
                      })
                    ),
                    column(
                      width = 3,
                      renderUI({
                        if(is.null(rv$correlated_measures_at_thresholds)) return()
                        ui = list()
                        ui[["samples"]] = numericInput(inputId = "partitionsPerThreshold", label = "samples per threshold", 
                                     value = 1, min = 1, width = '100%')
                        ui[["button"]] = actionButton(inputId = "generateThresholdClusterPreview", label = "generate cluster preview", width = '100%')
                        ui
                      })
                    ),
                    # column(
                    #   width = 3, br(),
                    #   renderUI({
                    #     if(is.null(rv$correlated_measures_at_thresholds)) return()
                    #     actionButton(inputId = "generateThresholdClusterPreview", label = "generate cluster preview", width = '100%')
                    #   })
                    # ),
                    column(
                      width = 2, br(),
                      renderUI({
                        if(is.null(rv$cluster_previews)) return()
                        downloadButton(outputId = "previewData", label = "preview data", 
                                       style = "background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;")
                      })
                    )
                  ),
                  renderUI({
                    dimReduction = input$dimReduction
                    if(is.null(dimReduction)) return()
                    if(dimReduction == 1)
                    {
                      tabsetPanel(
                        id = "previewTabset",
                        tabPanel(
                          title = "measures", br(),
                          renderUI({
                            if(input$dimReduction != 1) return()
                            if(is.null(rv$correlated_measures_at_thresholds)) return()
                            
                            scaled_phenovectors = rv$scaled_phenovectors
                            thresh_input = input$thresholdSlider
                            if(thresh_input == 1) thresh_input = 0.999
                            highly_cor = unlist(rv$correlated_measures_at_thresholds[[as.character(thresh_input)]])
                            retained = setdiff(1:ncol(scaled_phenovectors), highly_cor)
                            
                            allnames = colnames(scaled_phenovectors)
                            retained = allnames[retained]
                            
                            color = ifelse(allnames %in% retained, "green", "lightgray")
                            string = paste('<font color = "', color, '">', allnames, '</font>', sep = "")
                            string = paste(string, collapse = ", ")
                            HTML(string)
                          }),
                          hr(),br(),br(),br(),br()
                        ),
                        tabPanel(
                          title = "plots", br(),
                          plotting_pannels_ui(input, rv)
                        ),
                        tabPanel(
                          title = "clustering", br(),
                          renderPlot(width = 500, {
                            parameters_string = rv$parameters_string
                            cluster_previews = rv$cluster_previews[[parameters_string]]
                            correlated_measures_at_thresholds = rv$correlated_measures_at_thresholds
                            thresholds = names(correlated_measures_at_thresholds)
                            bar = pvtrv$preview_bar_clicked
                            thresh = thresholds[bar]
                            
                            cluster_counts = cluster_previews[[thresh]]$cluster_counts
                            if(length(cluster_counts) == 0) return()
                            title = paste("Cluster Counts at r < ", thresh, "\n", length(cluster_counts), "permutations")
                            hist(cluster_counts, main = title, xlab = "number of clusters")
                          })
                          # renderPlot(width = 500, height = 500,{
                          #   
                          #   #thresh = pvtrv$preview_bar_clicked
                          #   
                          #   scaled_phenovectors = rv$scaled_phenovectors
                          #   parameters_string = rv$parameters_string
                          #   cluster_previews_at_thresholds = rv$cluster_previews_at_thresholds[[parameters_string]]
                          #   correlated_measures_at_thresholds = rv$correlated_measures_at_thresholds
                          #   
                          #   thresholds = names(correlated_measures_at_thresholds)
                          #   bar = pvtrv$preview_bar_clicked
                          #   thresh = thresholds[bar]
                          #   
                          #   highly_cor = correlated_measures_at_thresholds[[thresh]]
                          #   clustering = cluster_previews_at_thresholds[[thresh]]$best_example
                          #   
                          #   if(is.null(clustering)) return()
                          #   
                          #   partition = clustering$partition
                          #   classes = clustering$classes
                          #   
                          #   keep_cols = setdiff(1:ncol(scaled_phenovectors), highly_cor)
                          #   filtered_phenovectors = as.matrix(scaled_phenovectors[partition,keep_cols])
                          #   
                          #   print(dim(filtered_phenovectors))
                          #   print(length(classes))
                          #   
                          #   num_clusters = length(unique(classes))
                          #   
                          #   colors = magma(num_clusters)
                          #   seq_colors = rep(NA, length(classes))
                          #   for(s in 1:length(colors)){
                          #     class_s = classes == s
                          #     seq_colors[class_s] = colors[s]
                          #   }
                          #   
                          #   tsn = Rtsne(filtered_phenovectors, verbose = TRUE)
                          #   embedding = tsn$Y
                          #   
                          #   xlims = range(embedding[,1])
                          #   ylims = range(embedding[,2])
                          #   title = paste(num_clusters, "Clusters")
                          #   plot(x = NULL, main = title, xlim = xlims, ylim = ylims, 
                          #        bty = "n", xlab = "dim 1", ylab = "dim 2")
                          #   
                          #   dot_size = 1
                          #   #points(x = embedding[,1], y = embedding[,2], pch = 19, col = "black", cex = 0.25)
                          #   points(x = embedding[,1], y = embedding[,2], pch = 19, col = seq_colors, cex = 1)
                          # })
                        )
                      )
                    }
                  })
                  
                ),
                tabPanel(
                  title = "PCA",
                  fluidRow(
                    column(
                      width = 6,
                      renderPlot(height = 300, {
                        pca = rv$pca
                        if(is.null(pca)) return()
                        
                        keep = input$keepPCslider
                        summ = summary(pca)$importance
                        pcdevs = summ[1,]
                        colors = rep("gray57", length(pcdevs))
                        #colors[1:keep] = "gray70"
                        #colors[keep] = "orange"
                        #colors[1:keep] = "orange"
                        #gohere
                        
                        preview_range = input$previewPCAslider
                        preview_indices = 1:length(pcdevs) >= preview_range[1] & 
                          1:length(pcdevs) <= preview_range[2]
                        
                        colors[preview_indices] = "gray70"
                        colors[keep] = "orange"
                        
                        
                        proportion = round(summ[3,keep], digits = 3) * 100
                        title = paste('Standard Deviations (PC',
                                      keep, ': ', round(pcdevs[keep], digits = 3), ')\n',
                                      proportion, "% of Variance Retained", sep = "")
                        barplot(pcdevs, col = colors, main = title)
                        
                        noise_distr = rv$pca_noise_floor
                        quarts = summary(noise_distr)[c(2,5)]
                        
                        abline(h = quarts[1], lty = 'dotted')
                        abline(h = quarts[2], lty = 'dotted')
                        text(x = length(pcdevs) * .6, y = quarts[2], pos = 3, 
                             labels = 'max sd for permuted data')
                      })
                    ),
                    renderUI({
                      column(
                        width = 6,
                        plotOutput(height = 300, outputId = "clusterPreviewBoxplots", click = "clusterPreviewClick",
                                   hover = hoverOpts(id = "clusterPreviewHover", delay = 40, delayType = "debounce", 
                                                     clip = FALSE, nullOutside = FALSE))
                      )
                    })
                    
                  ),
                  fluidRow(
                    column(width = 1),
                    column(
                      width = 4,
                      renderUI({
                        # if(is.null(rv$correlated_measures_at_thresholds)) return()
                        # 
                        # thresh_input = input$thresholdSlider
                        # range_min = max(0.2, thresh_input - 0.1)
                        # range_max = min(1, thresh_input + 0.1)
                        # sliderInput(inputId = "previewThresholdsSlider", label = "preview clusters at thresholds",
                        #             min = 0.2, max = 1, value = c(range_min, range_max), step = 0.05, width = '100%')
                        rotated = isolate(rv$rotated_phenovectors)
                        keep = input$keepPCslider
                        range_min = max(1, keep - 7)
                        range_max = min(ncol(rotated), keep + 7)
                        sliderInput(inputId = "previewPCAslider", label = "preview clusters with PCs",
                                    min = 1, max = ncol(rotated), value = c(range_min, range_max), step = 1, width = '100%')
                      })
                    ),
                    column(
                      width = 3,
                      renderUI({
                        # if(is.null(rv$correlated_measures_at_thresholds)) return()
                        # ui = list()
                        # ui[["samples"]] = numericInput(inputId = "partitionsPerThreshold", label = "samples per threshold", 
                        #                                value = 1, min = 1, width = '100%')
                        # ui[["button"]] = actionButton(inputId = "generateThresholdClusterPreview", label = "generate cluster preview", width = '100%')
                        # ui
                        ui = list()
                        ui[["samples"]] = numericInput(inputId = "partitionsPerPC", label = "samples per threshold",
                                                       value = 1, min = 1, width = '100%')
                        ui[["button"]] = actionButton(inputId = "generatePCAclusterPreview", label = "generate cluster preview", width = '100%')
                        ui
                      })
                    ),
                    column(
                      width = 2, br(),
                      renderUI({
                        # if(is.null(rv$cluster_previews_at_thresholds)) return()
                        # downloadButton(outputId = "previewData", label = "preview data", 
                        #                style = "background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;")
                      })
                    )
                  ),
                  tabsetPanel(
                    tabPanel(
                      title = "loadings",
                      fluidRow(
                        column(
                          width = 3, br(),
                          renderUI({
                            rotated = rv$rotated_phenovectors
                            col_names = colnames(rotated)
                            choices = 1:ncol(rotated)
                            names(choices) = col_names
                            selectInput(inputId = "selectPrinComp", label = "view component", 
                                        width = '100%', choices = choices, selected = input$selectPrinComp)
                          })
                        ),
                        column(
                          width = 3, br(),
                          renderUI({
                            #reload this element when a new component is selected
                            comp = as.numeric(input$selectPrinComp)
                            #don't react to changes, otherwise typing will be difficult.
                            #just load the colnames when switching between comps
                            rotated = isolate(rv$rotated_phenovectors)
                            name = colnames(rotated)[comp]
                            name = unlist(strsplit(name, split = "(", fixed = T))[2]
                            name = gsub(")", "", name, fixed = T)
                            textInput(inputId = "prinCompName", label = "name this component",
                                      width = '100%', value = name)
                          })
                        )
                      ),
                      fluidRow(
                        renderTable(rownames = TRUE, {
                          comp = as.numeric(input$selectPrinComp)
                          rotation = rv$pca$rotation
                          loadings = rotation[,comp]
                          loadings = loadings[order(loadings, decreasing = TRUE)]
                          loadings = as.matrix(loadings)
                          colnames(loadings) = "loadings"
                          loadings
                        })
                      )
                    ),
                    tabPanel(
                      title = "plots",
                      
                      plotting_pannels_ui(input, rv)
                    )
                  )
                  # barPlotsForPCA(input, rv, pvtrv),
                  # hr(),
                  # renderUI({
                  #   keep = input$keepDimsSlider
                  #   if(is.null(keep)) return()
                  #   
                  #   cumulativeProp = pvtrv$pcaCumulativeProp
                  #   HTML(paste("retaining principal components 1 through ", keep, 
                  #              " (", cumulativeProp[keep] * 100, "% of variance).", sep = ""))
                  # }),
                  # renderUI({
                  #   pca_loadings_ui(input, rv, pvtrv)
                  # })
                  #SHOW PCA ROTATION MATRIX
                  # renderUI({
                  #   ui = list()
                  #   ui[["hr"]] = hr()
                  #   ui[["table"]] = renderTable(rownames = TRUE,{
                  #     keep = input$keepDimsSlider
                  #     if(is.null(keep)) return()
                  #     
                  #     rotation = pvtrv$pcaRotation[,1:keep]
                  #     rotation
                  #   })
                  #   ui
                  # })
                ),
                tabPanel(
                  title = "permutation tests",
                  fluidRow(
                    column(
                      width = 8,
                      renderUI({
                        if(is.null(rv$permutation_test_data)) return()
                        
                        parameters_string = get_permutation_parameters(input, rv)
                        
                        permutation_data = rv$permutation_test_data[[parameters_string]]
                        print(permutation_data)
                        print(parameters_string)
                        ui = list()
                        if(is.null(permutation_data)) 
                        {
                          ui[['br']] = br()
                          available_settings = names(rv$permutation_test_data)
                          ui[['missing']] = HTML('no permutation results for these parameter settings.')
       
                          if(length(available_settings) > 0)
                          {
                            ui[['br2']] = br()
                            ui[['m']] = HTML('you have results for the following settings:')
                            ui[['br3']] = br()
                            string = ''
                            for(s in available_settings)
                            {
                              
                              ss = gsub(';', ', ', s)
                              ss = gsub('=', ' = ', ss)
                              ss = paste('<li>', ss, '</li>')
                              string = paste(string, ss)
                              #ui[[s]] = HTML(ss)
                              #ui[[paste(s, 'br')]] = br()
                            }
                            string = paste('<ul>', string, '</ul>')
                            ui[['settings']] = HTML(string)
                          }
                          
                          return(ui)
                        }
                          #return()
                        
                        ui[["plot"]] = renderPlot(height = 450, {
                          permutation_test_histogram(input, rv)
                        })
                        return(ui)
                      })
                    )
                  ),
                  fluidRow(
                    renderUI({
                      if(is.null(rv$permutation_test_data)) return()
                      
                      parameters_string = get_permutation_parameters(input, rv)
                      permutation_data = rv$permutation_test_data[[parameters_string]]
                      if(is.null(permutation_data)) return()
                      
                      column(
                        width = 3, br(),
                        h5(paste(length(permutation_data), "total permutations"))
                      )
                    }),
                    renderUI({
                      if(is.null(rv$permutation_test_data)) return()
                      
                      parameters_string = get_permutation_parameters(input, rv)
                      permutation_data = rv$permutation_test_data[[parameters_string]]
                      if(is.null(permutation_data)) return()
                      
                      column(
                        width = 3, br(),
                        downloadButton(outputId = "permutationPDF", label = "download PDF",
                                       style = rv$blue_button_style)
                      )
                    }),
                    renderUI({

                      permutation_data = rv$permutation_test_data
                      if(is.null(permutation_data)) 
                      {
                        ui = list()
                        ui[['br']] = br()
                        ui[['message']] = HTML('no permutation results yet')
                        return(ui)
                      }
                        
                      column(
                        width = 3, br(),
                        downloadButton(outputId = "permutationData", label = "permutation data",
                                       style = rv$blue_button_style)
                      )
                    })
                  )
                )
              )
            #}
          })

        )
      )
    }
  })
}