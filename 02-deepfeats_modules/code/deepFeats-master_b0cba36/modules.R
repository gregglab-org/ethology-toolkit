modUI = fluidPage(
  titlePanel("Modules"),
  uiOutput("modBody")
)

#SERIAL C++ DISTANCE VERSION OF IGP TEST
###################################################
###################################################
###finds the distances between each observation in 'data' 
#and returns a vector where the ith entry is the index of the nearest neighbor of observation i.
#the results are zero indexed to match c++ indexing.
#rows in data represent observations. the argument will be transposed when this function is called inside
#the IGP functions, because the IGP functions accept transposed data in order to math the IGP paper
# find_nearest_neighbors = function(data)
# {
#   distance = as.matrix(dist(data, method = "euclidean"))
#   diag(distance) = Inf
#   nearest_neighbors = rep(NA, nrow(data))
#   for(r in 1:nrow(data))
#   {
#     nearest_neighbors[r] = which.min(distance[r,]) - 1 #subtract 1 because c++ uses zero indexing
#   }
#   
#   return(nearest_neighbors)
# }

find_nearest_neighbors = function(data)
{
  data = t(data)
  nearest_neighbors = rep(NA, ncol(data))
  for(o in 1:ncol(data))
  {
    obs = matrix(data[,o])
    dis = squared_dist_between_cols(obs, data)
    dis[o] = Inf
    nearest_neighbors[o] = which.min(dis) - 1
  }
  return(nearest_neighbors)
}

#this function wraps the c++ function IGP_with_distance_cpp() 
#and formats the results so they look like IGP.clusterRepro().
#neares neighbors are calculated if they are not provided
igp_using_distance = function(Data, Centroids, nearest_neighbors = NULL)
{
  if(is.null(nearest_neighbors))
  {
    nearest_neighbors = find_nearest_neighbors(t(Data))
  }
  igp = IGP_with_distance_cpp(Data, Centroids, nearest_neighbors)
  Result = list()
  Result$Class = igp[1,]
  Result$IGP = igp[2, 1:ncol(Centroids)]
  Result$Size = igp[3, 1:ncol(Centroids)]
  Result
}
clusterRepro_using_distance <- function(Centroids, New.data, Number.of.permutations, 
                                        previous_run_igp = NULL, previous_run_size = NULL) {
  Result <- c()
  Features <- rownames(New.data)
  Features <- Features[which(Features %in% rownames(Centroids))]
  New.data <- New.data[Features,]
  Centroids <- Centroids[Features,]
  ###
  #Data = New.data
  ####
  #Calculation <- IGP.clusterRepro(New.data, Centroids)
  nearest_neighbors = find_nearest_neighbors(t(New.data)) #transpose data because the argument is already transposed
  Calculation = igp_using_distance(New.data, Centroids, nearest_neighbors)
  Actual.IGP <- Calculation$IGP
  Actual.Size <- Calculation$Size
  IGP = rep(NA, Number.of.permutations * nrow(Centroids))
  Size = rep(NA, Number.of.permutations * nrow(Centroids))
  
  SVD <- svd(Centroids)
  Centroids.prime <- Centroids%*%SVD$v
  vector_index = 1
  
  withProgress(message = "testing clusters", value = 0, {
    for (i in 1:Number.of.permutations) {
      New.centroids.prime <- permuteCol(Centroids.prime)
      New.centroids <- New.centroids.prime%*%t(SVD$v)
      rownames(New.centroids) <- rownames(Centroids)
      #Calculation <- IGP.clusterRepro(New.data, New.centroids)
      Calculation = igp_using_distance(New.data, New.centroids, nearest_neighbors)
      #IGP <- c(IGP, Calculation$IGP)
      #Size <- c(Size, Calculation$Size)
      start = vector_index
      end = start + length(Calculation$IGP) - 1
      IGP[start:end] = Calculation$IGP
      Size[start:end] = Calculation$Size
      
      vector_index = vector_index + length(Calculation$IGP)
      
      if(i %% 10 == 0)
      {
        incProgress(10/Number.of.permutations, detail = paste("permutation", i, "/", Number.of.permutations))
      }
    }
  })
  
  #consider new permutation results together with old results, if there are any
  IGP = c(previous_run_igp, IGP)
  Size = c(previous_run_size, Size)
  #length(unique(Size))
  #length(unique(Actual.Size))
  Result$p.value <- rep(NA, length(Actual.Size))
  Result$Number <- rep(NA, length(Actual.Size))
  for (i in 1:length(Actual.Size)) {
    if (length(which(Size == Actual.Size[i])) == 0 || Actual.Size[i] == 0) {
      Result$p.value[i] <- NA;
      Result$Number[i] <- 0;
    } else {
      Same.size <- IGP[which(Size == Actual.Size[i])];
      more_extreme = sum(Same.size >= Actual.IGP[i]) + 1
      total = length(Same.size) + 1
      Result$p.value[i] <- more_extreme / total
      Result$Number[i] <- length(Same.size);
    }
  }
  # sum(unique(Result$Number))
  Result$Actual.IGP <- Actual.IGP
  Result$Actual.Size <- Actual.Size
  #return the IGP and Size data so that more permutations can add to the results
  Result$permuted_size = Size
  Result$permuted_igp = IGP
  return(Result)
}
###################################################
###################################################




#ATTEMPT AT PARALLEL C++ VERSION OF IGP TEST
###################################################
###################################################
#permutes centroids and returns their sizes and IGP scores using igp_using_distance()
#only used in parallel version?
IGP_single_permutation = function(i){
  New.centroids.prime <- permuteCol(Centroids.prime)
  New.centroids <- New.centroids.prime%*%t(SVD$v)
  #rownames(New.centroids) <- rownames(Centroids)
  igp_using_distance(New.data, New.centroids, nearest_neighbors)
}
#sets up a cluster (on this computer) and runs IGP_single_permutation() in parallel batches.
#this function expects observations to be in columns, matching the IGP paper
parallel_clusterRepro_using_distance <- function(Centroids, New.data, Number.of.permutations) {
  #input validation from the original package
  Result <- c()
  Features <- rownames(New.data)
  Features <- Features[which(Features %in% rownames(Centroids))]
  New.data <- New.data[Features,]
  Centroids <- Centroids[Features,]
  
  #the old code computed nearest neighbors inside each IGP.clusterRepro() call.
  #since New.data never changes (only the centroids are permuted), this only has to be computed once.
  #finding the nearest neighbor to each observation is most of the work; 
  #we have to compute a distance matrix (or correlation matrix) that is obs x obs 
  #(realistically 25 to 250 million entries) - there's no reason to do this more than once.
  #also, only the nearest neighbors information is used
  
  #data is transposed because find_nearest_neighbors() accepts data with observations in the rows
  nearest_neighbors = find_nearest_neighbors(t(New.data))
  Calculation = igp_using_distance(New.data, Centroids, nearest_neighbors)
  #observed cluster sizes and IGP scores to be compared to permuted clusters
  Actual.IGP <- Calculation$IGP
  Actual.Size <- Calculation$Size
  
  
  SVD <- svd(Centroids)
  Centroids.prime <- Centroids%*%SVD$v
  
  
  withProgress(message = "testing clusters", value = 0, {
    
    incProgress(0, detail = "setting up workers...")
    #this sets up the cluster using the cores on this computer. 
    #This will have to be edited in order to use Kings peak nodes
    #TODO pass cluster as an argument?
    ###########################################
    print("setting up workers")
    numcores = detectCores() - 1
    cl = makeCluster(numcores)
    ###########################################
    
    #pass the cluster nodes all the necessary data and functions
    clusterExport(
      cl,
      c("Centroids","Centroids.prime","New.data","SVD","igp_using_distance", 
        "IGP_with_distance_cpp", "nearest_neighbors","permuteCol"),
      envir = environment()
    )
    
    #c++ functions sourced using Rcpp are not recognized by the cluster nodes like ordinary R functions.
    #this is a workaround that takes a fair amount of overhead time
    ###############################
    worker_init = function()
    {
      library(Rcpp)
      #what should the working directory be if the node is on kings peak? or the app?
      #setwd("~/Desktop/R/igpRewrite/")
      sourceCpp("igp_cpp.cpp")
    }
    clusterCall(cl, worker_init)
    ###############################
    
    #SET UP BATCHES
    #batches are only necessary so that the app can update a progress bar in the UI inbetween batches
    batchsize = numcores * 4 #having multiple jobs run in serial on each node might reduce overhead...hard to test
    flr = 1
    cel = min(flr + batchsize - 1, Number.of.permutations)
    batches = ceiling(Number.of.permutations / batchsize)
    
    #pre-allocate these arrays to avoid concatenation using c(), which leads quadratic runtime
    IGP = rep(NA, Number.of.permutations * nrow(Centroids))
    Size = rep(NA, Number.of.permutations * nrow(Centroids))
    
    vector_index = 1
    
    for(b in 1:batches){
      
      incProgress(0, detail = paste("permutation ", flr, ":", cel, " / ", Number.of.permutations))
      
      #PERMUTE CENTROIDS AND COMPUTE NULL IGPs
      ##############################################################
      batch_results = parLapply(cl, flr:cel, IGP_single_permutation)
      ##############################################################
      
      #for each result returned by parLapply
      for(i in 1:length(batch_results))
      {
        Calculation = batch_results[[i]]
        igp = Calculation$IGP
        size = Calculation$Size
        
        start = vector_index
        end = start + length(size) - 1
        IGP[start:end] = igp
        Size[start:end] = size
        
        vector_index = vector_index + length(igp)
      }
      
      incProgress(batchsize/Number.of.permutations)
      # if(b %% 25 == 0)
      # {
      #   print(paste(b, "/", batches))
      # }
      
      flr = cel + 1
      cel = min(flr + batchsize - 1, Number.of.permutations)
    }
  })
  stopCluster(cl)
  
  Result$p.value <- c(NA, length(Actual.Size))
  Result$Number <- c(NA, length(Actual.Size))
  for (i in 1:length(Actual.Size)) {
    if (length(which(Size == Actual.Size[i])) == 0 || Actual.Size[i] == 0) {
      Result$p.value[i] <- NA;
      Result$Number[i] <- 0;
    } else {
      Same.size <- IGP[which(Size == Actual.Size[i])];
      Result$p.value[i] <- length(which(Same.size >= Actual.IGP[i]))/length(Same.size);
      Result$Number[i] <- length(Same.size);
    }
  }
  Result$Actual.IGP <- Actual.IGP
  Result$Actual.Size <- Actual.Size
  return(Result)
}
###################################################
###################################################






#COPIED SOURCE CODE FOR ORIGINAL IGP TEST
###################################################
###################################################
#helper function for IGP stuff
permuteCol <- function(x) {
  dd <- dim(x)
  n <- dd[2]
  p <- dd[1]
  mm <- runif(length(x)) + rep(seq(n) * 10, rep(p, n))
  matrix(x[order(mm)], p, n, byrow = FALSE)
}
IGP.clusterRepro <- function(Data, Centroids) {
  Result <- c()
  Class <- rep(NA, ncol(Data))
  names(Class) <- colnames(Data)
  Features <- rownames(Data)
  Features <- Features[which(Features %in% rownames(Centroids))]
  Data <- Data[Features,]
  Centroids <- Centroids[Features,]
  
  Correlation <- cor(Data, Centroids, use = "pairwise.complete.obs", method = "pearson")
  
  for (i in 1:nrow(Correlation)) {
    Class[i] <- which.max(Correlation[i,])
  }
  Correlation <- cor(Data, method = "pearson", use = "pairwise.complete.obs")
  diag(Correlation) <- -Inf
  Classification <- matrix(0, ncol(Centroids), ncol(Centroids))
  for (i in 1:nrow(Correlation)) {
    Classification[Class[i], Class[which.max(Correlation[i,])]] <- Classification[Class[i], Class[which.max(Correlation[i,])]] + 1
  }
  Result$Class <- Class
  Result$IGP <- diag(Classification)/rowSums(Classification)
  Result$Size <- rowSums(Classification)
  return(Result)
}
clusterRepro <- function(Centroids, New.data, Number.of.permutations) {
  Result <- c()
  Features <- rownames(New.data)
  Features <- Features[which(Features %in% rownames(Centroids))]
  New.data <- New.data[Features,]
  Centroids <- Centroids[Features,]
  Calculation <- IGP.clusterRepro(New.data, Centroids)
  Actual.IGP <- Calculation$IGP
  Actual.Size <- Calculation$Size
  IGP <- c()
  Size <- c()
  
  SVD <- svd(Centroids)
  Centroids.prime <- Centroids%*%SVD$v
  for (i in 1:Number.of.permutations) {
    New.centroids.prime <- permuteCol(Centroids.prime)
    New.centroids <- New.centroids.prime%*%t(SVD$v)
    rownames(New.centroids) <- rownames(Centroids)
    Calculation <- IGP.clusterRepro(New.data, New.centroids)
    IGP <- c(IGP, Calculation$IGP)
    Size <- c(Size, Calculation$Size)
  }
  Result$p.value <- c(NA, length(Actual.Size))
  Result$Number <- c(NA, length(Actual.Size))
  for (i in 1:length(Actual.Size)) {
    if (length(which(Size == Actual.Size[i])) == 0 || Actual.Size[i] == 0) {
      Result$p.value[i] <- NA;
      Result$Number[i] <- 0;
    } else {
      Same.size <- IGP[which(Size == Actual.Size[i])];
      Result$p.value[i] <- length(which(Same.size >= Actual.IGP[i]))/length(Same.size);
      Result$Number[i] <- length(Same.size);
    }
  }
  Result$Actual.IGP <- Actual.IGP
  Result$Actual.Size <- Actual.Size
  return(Result)
}
###################################################
###################################################

#MULTI-CORE VERSION OF ORIGINAL IGP TEST
###################################################
###################################################
#body of clusterRepro, called in parallel
IGPperm = function(i){
  New.centroids.prime <- permuteCol(Centroids.prime)
  New.centroids <- New.centroids.prime%*%t(SVD$v)
  rownames(New.centroids) <- rownames(Centroids)
  Calculation <- IGP.clusterRepro(New.data, New.centroids)
  
  paste(Calculation$IGP, Calculation$Size, sep = "_")
  #c(Calculation$IGP, Calculation$Size)
}
#copied source code from clusterRepro package, modified to be parallel
parClusterRepro <- function(Centroids, New.data, Number.of.permutations) {
  Result <- c()
  Features <- rownames(New.data)
  Features <- Features[which(Features %in% rownames(Centroids))]
  New.data <- New.data[Features,]
  Centroids <- Centroids[Features,]
  Calculation <- IGP.clusterRepro(New.data, Centroids)
  Actual.IGP <- Calculation$IGP
  Actual.Size <- Calculation$Size
  IGP <- c()
  Size <- c()
  
  SVD <- svd(Centroids)
  Centroids.prime <- Centroids%*%SVD$v
  
  #set up batches
  numcores = detectCores()
  cl = makeCluster(numcores)
  clusterExport(
    cl,
    c("Centroids","Centroids.prime","New.data","SVD","IGP.clusterRepro","permuteCol"),
    envir = environment()
  )
  
  batchsize = numcores * 4
  flr = 1
  cel = min(flr + batchsize - 1, Number.of.permutations)
  batches = ceiling(Number.of.permutations / batchsize)
  
  IGP = NULL
  Size = NULL
  withProgress(message = "testing clusters", value = 0, {
    for(b in 1:batches){
      
      incProgress(0, detail = paste("permutation ", flr, ":", cel, " / ", Number.of.permutations))
      
      calc = parLapply(cl, flr:cel, IGPperm)
      calcv = unlist(calc)
      # igp = calcv[seq(from = 1, to = length(calcv), by = 2)]
      # size = calcv[seq(from = 2, to = length(calcv), by = 2)]
      
      igp <- as.numeric(sapply(calcv, function(x){
        igp0 <- unlist(strsplit(x, "_"))[1]
        return(igp0)
      }))
      size <- as.numeric(sapply(calcv, function(x){
        size0 <- unlist(strsplit(x, "_"))[2]
        return(size0)
      }))
      
      IGP = c(IGP, igp)
      Size = c(Size, size)
      
      incProgress(batchsize/Number.of.permutations)
      
      flr = cel + 1
      cel = min(flr + batchsize - 1, Number.of.permutations)
    }
  })
  stopCluster(cl)
  
  Result$p.value <- c(NA, length(Actual.Size))
  Result$Number <- c(NA, length(Actual.Size))
  for (i in 1:length(Actual.Size)) {
    if (length(which(Size == Actual.Size[i])) == 0 || Actual.Size[i] == 0) {
      Result$p.value[i] <- NA;
      Result$Number[i] <- 0;
    } else {
      Same.size <- IGP[which(Size == Actual.Size[i])];
      Result$p.value[i] <- length(which(Same.size >= Actual.IGP[i]))/length(Same.size);
      Result$Number[i] <- length(Same.size);
    }
  }
  Result$Actual.IGP <- Actual.IGP
  Result$Actual.Size <- Actual.Size
  return(Result)
}
###################################################
###################################################




computeCentroids = function(phenovectors, classifications){
  clusters = unique(classifications)
  
  #conpute the centroids for each cluster
  centroids = c()
  for(cluster in 1:length(clusters)){
    #select all sequences belonging to this cluster
    phenovectorsInCluster = phenovectors[classifications == clusters[cluster],]
    #in case there is only one sequence in a cluster, the data still has to be 2D, 1 x nfeatures
    phenovectorsInCluster = rbind(phenovectorsInCluster)
    cluster_centroid = colMeans(phenovectorsInCluster)
    centroids = rbind(centroids, cluster_centroid)
  }
  
  colnames(centroids) = colnames(phenovectors)
  rownames(centroids) = clusters
  
  centroids = na.omit(centroids)
  
  #when centroids are defined, the centroid labeled "1" is the colMeans of 
  #all the training sequences labeled "1" by cutreeDynamic.
  #centroid "1" is not necessarily in row 1 of centroids.
  #it is important to reorder centroids so that cluster labels correspond to row numbers,
  #because IGP.clusterRepro() and clusterRepro() ignore the names of centroids.
  #they will return vectors where the first element corresponds to the first column of t(centroids),
  #not the centroid labeled "1" 
  centroids = centroids[order(as.numeric(rownames(centroids))),]

  return(centroids)
}
#splits the data into train and test sets and performs clustering on the training set.
#after this function is finished, the dendrogram in the 'clusters' tab will get drawn
#TODO bug fix
partition_and_cluster = function(input, rv){
  phenovectors = rv$filteredpv
  #in case we remove NAs (otherwise rows_after_trimming will be all rows)
  #this subset should be applied to all dataframes (it has already been appl)
  keeprows = rv$rows_after_trimming_badVals
  
  temporal_data = rv$temporalData[keeprows,]
  meta_data = rv$metaData[keeprows,]
  coords = rv$sequence_coordinates[keeprows,] #NEW added 8-25-20
  #at this stage, all data frames (temporal data, meta data, phenovectors) 
  #should be in the same order as sequence coordinates
  # comp = rownames(temporal_data) != rownames(coords)
  # if(any(comp))
  # {
  #   print('the big mismatch!!!')
  #   print(length(which(comp)))
  # } else 
  # {
  #   print('there were no mismatches')
  # }

  #BALANCED PARTITION
  trainsplit = 0.5 #input$trainsplit
  seed = rv$cluster_seed
  set.seed(seed)
  #if no balancing factors are chosen, sample randomly
  if(is.null(input$balance)){
    n = nrow(phenovectors)
    trainIndices = sample(n, size = round(n * trainsplit))
  } 
  else {
    #otherwise, create a balanced partition based on the contents of the cimar keys
    #balanceFactors = input$balance
    balanceFactors = rv$balance_factors

    #TODO find bug where there is only 1 balancing factor
    balance_columns = meta_data[,colnames(meta_data) %in% balanceFactors]
    ids = apply(as.matrix(balance_columns), 1, paste, collapse = "_")
    
    set.seed(seed)
    trainIndices = createDataPartition(ids, p = trainsplit, list = FALSE)
  }
  
  #separate train data from test data
  train_data = phenovectors[trainIndices,]
  test_data = phenovectors[-trainIndices,]
  #the other data frames have to be partitioned too, in order to match
  #first do na.omit if needed
  temporal_data_train = temporal_data[trainIndices,]
  temporal_data_test = temporal_data[-trainIndices,]
  meta_data_train = meta_data[trainIndices,]
  meta_data_test = meta_data[-trainIndices,]
  coords_train = coords[trainIndices,] #NEW added 8-25-20
  coords_test = coords[-trainIndices,] #NEW added 8-25-20
  
  
  #perform clustering on the training part
  cm = rv$clustMethod
  cs = rv$minClustSize
  tc = rv$treeCutMethod
  ds = rv$deepSplit
  
  dissimilarity = dist(train_data)
  tree = hclust(dissimilarity, method = cm)
  train_classifications = cutreeDynamic(tree, minClusterSize = cs, distM = as.matrix(dissimilarity),
                         method = tc, deepSplit = ds, verbose = 0)
  
  cluster_data_train = data.frame(cluster = train_classifications, modular = NA, partition = "train", 
                                 row.names = rownames(train_data))
  
  #centroids are ordered so that the cluster labeld "1" is at row 1
  #also sequences can be unassigned, with label "0". "0" should be the first row in that case
  centroids = computeCentroids(phenovectors = train_data, train_classifications)
  
  #AFTER COMPUTING THE CLUSTERS AND THE CENTROIDS, 
  #ASSIGN SEQUENCES IN THE TEST PARTION TO CLUSTERS
  ####################################################################################
  ####################################################################################
  #test_partition_IGP = IGP.clusterRepro(Data = t(test_data), Centroids = t(centroids))
  test_partition_IGP = igp_using_distance(Data = t(test_data), Centroids = t(centroids))
  ####################################################################################
  ####################################################################################
  test_classifications = test_partition_IGP$Class
  
  #TODO May 28 the big bug fix
  if(0 %in% train_classifications)
  {
    print("inside fix")
    test_classifications = test_classifications - 1
  }
  
  
  cluster_data_test = data.frame(cluster = test_classifications, modular = NA, partition = "test", row.names = rownames(test_data))
  
  
  
  #TODO move to rv
  rv$centroids = centroids
  
  #THESE FOUR DATA FRAMES ARE ORDERED THE SAME,
  #THIS MEANS THAT ANY SUBSETTING OR REORDERING DONE TO ONE MUST BE DONE TO ALL OTHERS
  #IN ORDER TO MATCH
  rv$grouped_phenovectors = rbind(train_data, test_data)
  rv$grouped_temporal_data = rbind(temporal_data_train, temporal_data_test)
  rv$grouped_meta_data = rbind(meta_data_train, meta_data_test)
  rv$grouped_cluster_data = rbind(cluster_data_train, cluster_data_test)
  rv$grouped_coords = rbind(coords_train, coords_test)
  
  
  rv$cluster_tree = tree
  rv$tree_classes = train_classifications
}

#called when the user presses 'IGP validation'. 
#runs the permutation tests and collects the results in mdrv$igpData
igpClusterValidity = function(input, rv){
  
  #test_data = mdrv$testd
  phenovectors = rv$grouped_phenovectors
  cluster_data = rv$grouped_cluster_data
  test_data = phenovectors[cluster_data$partition == "test",]
  centroids = rv$centroids
  
  
  
  #get the number of permutations from the UI
  pnum = input$igpPermNum
  #run the parallel IGP permutation tests. clusterRepro wants the data transposed.
  #combine with existing permutation results if there are any
  ####################################################################################
  ####################################################################################
  #igpResults = parClusterRepro(Centroids = t(centroids), New.data = t(test_data), Number.of.permutations = pnum)
  # igpResults = parallel_clusterRepro_using_distance(Centroids = t(centroids), New.data = t(test_data),
  #                                                   Number.of.permutations = pnum)
  igpResults = clusterRepro_using_distance(Centroids = t(centroids), New.data = t(test_data),
                                           Number.of.permutations = pnum,
                                           previous_run_igp = rv$all_permutation_results_igp,
                                           previous_run_size = rv$all_permutation_results_size)
  rv$all_permutation_results_size = igpResults$permuted_size
  rv$all_permutation_results_igp = igpResults$permuted_igp
  
  ####################################################################################
  ####################################################################################
  
  #compute q values from p values
  pvals = igpResults$p.value
  pvals[is.na(pvals)] = 1 #na can happen if a cluster had no sequences assigned to it
  
  # ADDED SEP 9 2020
  ####################################################################################
  #qvals = p.adjust(pvals, method = "fdr")
  
  #storey q-value method
  ####################################################################################
  #append a 1 to p values if necessary for qvalue() to work
  append_1 = !any(pvals >= 0.95)
  if(append_1)
  {
    pvals = c(1, pvals)
  }
  qvObject = qvalue(pvals)
  qvals = qvObject$qvalues
  #remove the 1 after computing q values
  if(append_1)
  {
    pvals = pvals[-1]
    qvals = qvals[-1]
  }
  ####################################################################################
  

  #collect pvals, qvals, and IGP score as columns in a data frame.
  igpData = data.frame(pvals = pvals, qvals = qvals,  igp = igpResults$Actual.IGP,
                       size = igpResults$Actual.Size, perms = igpResults$Number)
  #rownames(igpData) = 1:nrow(igpData)
  rownames(igpData) = rownames(centroids) #in case the centroids have a "0" label

  rv$igpData = igpData
  rv$qvalue_object = qvObject
  #rv$qvalue_object = NULL
  

}
#runs after igpClusterValidity() and also reacts to changes in the FDR slider
findSigClusters = function(input, rv){
  
  igpResults = rv$igpData
  cluster_data = rv$grouped_cluster_data

  FDR = input$FDR
  clusters = rownames(rv$centroids)
  
  #clusters whose q values are statistically significant
  modular_clusters = clusters[igpResults$qvals <= FDR] 
  #vector with TRUE/FALSE entries for each sequence
  modular_sequences = cluster_data$cluster %in% modular_clusters
  rv$grouped_cluster_data$modular = modular_sequences
  
  rv$modular_clusters = modular_clusters
  
}


#FUNCTIONS FOR DOWNLOADING DATA
############################################################
############################################################
#dialogue box with download buttons and their discriptions
download_dialoge = function(rv){
  showModal(
    modalDialog(
      easyClose = TRUE,
      title = "Download data",
      renderUI({
        choices = c("Rdata", "txt")
        choice_names = c("download as R dataframe object", "download as delimited text file")
        radioButtons(inputId = "downloadFileType", label = NULL, choiceValues = choices, choiceNames = choice_names)
      }),
      renderUI({
        button_style ="background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;"
        ui_list = list()
        ui_list[["text"]] = h5("the following data frames have corresponding rows, 
                               so they can be used to subset one another. 
                               Each row is a single sequence, named by CIMAR strings")
        ui_list[["hr"]] = hr()
        ui_list[["pvtext"]] = HTML("numeric data frame of all phenovectors")
        ui_list[["pv"]] = downloadButton(outputId = "phenovectorDownload", label = "download phenovectors",
                                        style = button_style)
        modular = rv$grouped_cluster_data$modular
        if(any(is.na(modular)))
        {
          message = "<font color = red>no modules found yet</font>"
        }
        else
        {
          message = "<font color = green>modules found</font>"
        }
        ui_list[["clustText"]] = HTML(paste("cluster assignments (numeric), partition (string of 'train' or 'test'), 
                                      and modularity (logical) if modules have been identified.", message))
        ui_list[["clust"]] = downloadButton(outputId = "clusterDownload", label = "download cluster assignments",
                                        style = button_style)
        ui_list[["timetext"]] = HTML("start and end times, start and end rows, 
                                     and order of expression within the original file")
        ui_list[["time"]] = downloadButton(outputId = "temporalDownload", label = "download temporal data",
                                        style = button_style)
        ui_list[["metatext"]] = HTML("meta data for each sequence")
        ui_list[["meta"]] = downloadButton(outputId = "metaDownload", label = "download meta data",
                                           style = button_style)
        
        # ui_list[["br"]] = br()
        # ui_list[["text2"]] = h5("Other Data")
        ui_list[["hr2"]] = hr()
        ui_list[["centText"]] = HTML("centriods for each cluster")
        ui_list[["cents"]] = downloadButton(outputId = "centroidDownload", label = "download centroids",
                                            style = button_style)
        message = NULL
        ui_list[["igpText"]] = HTML("results of IGP permutation test")
        if(is.null(rv$igpData))
        {
          ui_list[["igpdownload"]] = HTML("<font color = red>no IGP data yet</font>")
        }
        else
        {
          ui_list[["igpdownload"]] = downloadButton(outputId = "igpDownload", label = "download IGP data",
                                                    style = button_style)
        }
        ui_list
      })
      #style ="background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;"
    )
  )
}

#adds the correct extention based on the input
make_filename = function(string, input){
  extension = input$downloadFileType
  study = input$studyName
  if(nchar(study) > 0)
  {
    name = paste(study, string, sep = "_")
  }
  else {
    name = string
  }
  paste(name, extension, sep = ".")
}

phenovector_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_filename("phenovectors", input)
    },
    content = function(filename)
    {
      phenovectors = rv$grouped_phenovectors
      #phenovectors = rv$colNormPhenovectors
      file_type = input$downloadFileType
      if(file_type == "Rdata")
      {
        save(file = filename, phenovectors)
      } 
      else 
      {
        write.table(file = filename, phenovectors, sep = "\t")
      }
    }
  )
}
cluster_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_filename("cluster_data", input)
    },
    content = function(filename)
    {
      cluster_data = rv$grouped_cluster_data
      file_type = input$downloadFileType
      if(file_type == "Rdata")
      {
        save(file = filename, cluster_data)
      } 
      else 
      {
        write.table(file = filename, cluster_data, sep = "\t")
      }
    }
  )
}
temporal_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_filename("temporal_data", input)
    },
    content = function(filename)
    {
      temporal_data = rv$grouped_temporal_data
      file_type = input$downloadFileType
      if(file_type == "Rdata")
      {
        save(file = filename, temporal_data)
      } 
      else 
      {
        write.table(file = filename, temporal_data, sep = "\t")
      }
    }
  )
}
meta_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_filename("meta_data", input)
    },
    content = function(filename)
    {
      meta_data = rv$grouped_meta_data
      file_type = input$downloadFileType
      if(file_type == "Rdata")
      {
        save(file = filename, meta_data)
      } 
      else 
      {
        write.table(file = filename, meta_data, sep = "\t")
      }
    }
  )
}
centroids_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_filename("centroids", input)
    },
    content = function(filename)
    {
      centroids = rv$centroids
      file_type = input$downloadFileType
      if(file_type == "Rdata")
      {
        save(file = filename, centroids)
      } 
      else 
      {
        write.table(file = filename, centroids, sep = "\t")
      }
    }
  )
}
igp_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_filename("IGP_data", input)
    },
    content = function(filename)
    {
      igpData = rv$igpData
      file_type = input$downloadFileType
      if(file_type == "Rdata")
      {
        save(file = filename, igpData)
      } 
      else 
      {
        write.table(file = filename, igpData, sep = "\t")
      }
    }
  )
}
#pdf downloads
############################################################


mod_heatmap_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_pdf_filename("modular_centroids_heatmap", input)
    },
    content = function(filename)
    {
      centroids = isolate(rv$centroids)
      modules = rv$modular_clusters
      centroids = centroids[rownames(centroids) %in% modules,]
      drawHeatMap(centroids, input$modHeatmapSettings, "centroids for modular clusters", file = filename)
    }
  )
}
nonmod_heatmap_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_pdf_filename("nonmodular_centroids_heatmap", input)
    },
    content = function(filename)
    {
      centroids = isolate(rv$centroids)
      modules = rv$modular_clusters
      centroids = centroids[!(rownames(centroids) %in% modules),]
      drawHeatMap(centroids, input$nonmodHeatmapSettings, "centroids for modular clusters", file = filename)
    }
  )
}
seq_heatmap_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      make_pdf_filename("all_sequences_heatmap", input)
    },
    content = function(filename)
    {
      drawHeatMap(rv$filteredpv, input$seqHeatmapSettings, "phenovectors for all sequences",
                  labelPrefix = NULL, file = filename)
    }
  )
}
igp_distr_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      selected_cluster = input$viewIGPforCluster
      name = paste("IGP_distribution_cluster", selected_cluster, sep = "_")
      make_pdf_filename(name, input)
    },
    content = function(filename)
    {
      pdf(file = filename, width = 7, height = 4)
      draw_igp_distribution(input, rv)
      dev.off()
      
    }
  )
}
dendro_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      name = "dendrogram"
      cluster = input$selectClusterPDF
      if(cluster == "none")
      {
        cluster = NULL
      }
      else
      {
        cluster = gsub(" ", "", cluster)
        name = paste(name, cluster, sep = "_")
      }
      name = make_pdf_filename(name, input)
      return(name)
    }, 
    content = function(filename)
    {
      cluster = input$selectClusterPDF
      if(cluster == "none") {
        cluster = NULL
      } else {
        cluster = unlist(strsplit(cluster, split = " "))[2]
        cluster = as.numeric(cluster)
      }
      
      if(rv$igp_finished)
      {
        pdf(file = filename, width = 10, height = 6.5)
        layout(matrix(c(1,2,3)), heights = c(385, 75, 90))
        drawDendrogram(input, rv, pdf = TRUE)
        draw_colored_bars(input, rv, cluster)
        drawModuleBars(input, rv, cluster)
        dev.off()
      }
      else
      {
        pdf(file = filename, width = 10, height = 5.5)
        layout(matrix(c(1,2)), heights = c(385,75))
        drawDendrogram(input, rv, pdf = TRUE)
        draw_colored_bars(input, rv, cluster)
        dev.off()
      }
    }
    
  )
}
tsne_pdf_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      name = "tSNE_map"
      cluster = input$selectClusterPDF
      if(cluster == "none")
      {
        cluster = NULL
      }
      else
      {
        cluster = gsub(" ", "", cluster)
        name = paste(name, cluster, sep = "_")
      }
      name = make_pdf_filename(name, input)
      return(name)
    },
    content = function(filename)
    {
      cluster = input$selectClusterPDF
      if(cluster == "none") {
        pdf(file = filename, width = 9, height = 6)
        draw_tsne_pdf(input, rv)
        dev.off()
      } else {
        cluster = unlist(strsplit(cluster, split = " "))[2]
        cluster = as.numeric(cluster)
        
        phenovectors = rv$grouped_phenovectors
        cluster_data = rv$grouped_cluster_data
        temporal_data = rv$grouped_temporal_data
        centroids = rv$centroids
        
        cluster_indices = cluster_data$cluster == cluster
        cluster_sequences = phenovectors[cluster_indices,]
        cluster_temporal = temporal_data[cluster_indices,]
        cluster_centroid = as.matrix(centroids[cluster,])
        
        dists = squared_dist_between_cols(cluster_centroid, t(cluster_sequences))
        ord = order(dists)
        closest = ord[1]
        closest2 = ord[2]
        
        pdf(file = filename, width = 12, height = 6)
        layout_mat = matrix(c(1,1,2,3), nrow = 2)
        layout(layout_mat, widths = c(9,3))
        draw_tsne_pdf(input, rv)
        margins = c(2,0,3.5,0) #bottom, left, top, right
        par(mar = margins)
        draw_example_3d(input, rv, cluster_temporal, closest)
        margins = c(2,0,3.5,0)
        par(mar = margins)
        draw_example_3d(input, rv, cluster_temporal, closest2)
        dev.off()
      }
    }
  )
}
pie_pdf_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      name = make_pdf_filename("module_pie_charts", input)
      return(name)
    },
    content = function(filename)
    {
      pdf(file = filename, width = 3, height = 8)
      draw_vertical_pies(rv)
      dev.off()
    }
  )
}
examples_pdf_download_handler = function(input, rv){
  downloadHandler(
    filename = function()
    {
      cluster = rv$selected_cluster
      prefix = ifelse(cluster %in% rv$modular_clusters, "module", "cluster")
      name = make_pdf_filename(paste(prefix, cluster, "_examples", sep = ""), input)
      return(name)
    },
    content = function(filename)
    {
      pdf(file = filename, width = 10, height = 7)
      draw_examples_pdf(input, rv)
      dev.off()
    }
  )
}
############################################################


#FUNCTIONS FOR DRAWING RESULTS
############################################################
############################################################
#reacts to a change in the training data clustering produced by partiton().
#it also saves the leaves of the dendrogram in the order that they're plotted.
#the colored bars and tsne functions use this ordering to select the same coloring scheme.
drawDendrogram = function(input, rv, pdf = FALSE) {
  
  classes = rv$tree_classes
  tree = rv$cluster_tree
  
  if(is.null(classes)) return()
  print("working on dendrogram...")

  dend = as.dendrogram(tree)
  #order the sequences based on the (depth first?) traversal order of the tree so that they correspond to the correct leaves.
  #that way sequences belonging to the same cluster will be next to each other and match the clusters in the dendrogram
  dendroLeaves = classes[order.dendrogram(dend)]
  rv$dendrogram_leaves = dendroLeaves
  
  clusters = unique(dendroLeaves)
  clusters = clusters[clusters != 0] #branches_attr_by_clusters wants the unique NON-ZERO cluster labels
  nclusters = length(clusters)
  #randomly sample a color for each cluster from the 'magma' palette
  colorGradient = magma(nclusters, begin = 0, end = 0.9)
  #set the seed so that the same clusters have identical dendrograms when plotted
  set.seed(131)
  clusterColors = sample(colorGradient)
  
  ordered_colors = clusterColors[order(clusters)]
  rv$cluster_colors_from_dendro = ordered_colors
  #color the branches of the dendrogram by cluster
  #return()
  if(!input$showDendro & !pdf) return()
  dend = branches_attr_by_clusters(dend, dendroLeaves, values = clusterColors)
  dend = suppressWarnings(set(dend, "labels", value = "")) #labels aren't needed
  
  title = paste(nclusters, "Training Data Clusters")
  
  par(mar = c(0,4,4,0))
  plot(dend, main = title)
}

#this function takes a vector of colors (hex characters produced by R's color palettes),
#and grays out all except the highlighted indices. used in tsne plot and both colored bars
gray_out_colors = function(colors, hightlight_indices){
  cl = gsub("#", "", colors)
  redhex = substr(cl, start = 1, stop = 2)
  greenhex = substr(cl, start = 3, stop = 4)
  bluehex = substr(cl, start = 5, stop = 6)
  
  redhex = paste("0x", redhex, sep = "")
  greenhex = paste("0x", greenhex, sep = "")
  bluehex = paste("0x", bluehex, sep = "")
  
  red = (strtoi(redhex) + 500) / 3
  green = (strtoi(greenhex) + 500) / 3
  blue = (strtoi(bluehex) + 500) / 3
  
  grayed = rgb(red, green, blue, maxColorValue = 255)
  
  grayed[hightlight_indices] = colors[hightlight_indices]
  return(grayed)
}

#this function determines which cluster should be highlighted in the colored bars.
#there are three ways that a cluster can be selected using the mouse:
# (1) hovering over colored bars (top) (2) hovering over module bars (bottom)
# (3) hovering over the tsne plot.
#(1) and (2) behave identically, and their mouse signals can be used interchangeably.
#(3) should be checked only if (1) and (2) do not have a signal coming from a mouse hover.
#since the colored bars and the tsne plot react to each other, 
#this function handles half of their communication (the other half is handled in draw_interactive_tsne).
#the logic here could be much better - 
#it currently results in multiple duplicate invocations of each function
which_cluster_to_highlight = function(input, rv, dendrogram_leaves){
  #colored bars and module bars behave the same with the mouse - 
  #if one is null (not hovering), check if the other is hovering.
  #always check the mouse saved in rv first (for persistent hovering)
  mouse_hover = rv$colored_bars_hover
  new_mouse_hover = input$coloredBarsHover
  if(rv$igp_finished)
  {
    if(is.null(new_mouse_hover)) new_mouse_hover = input$moduleBarsHover
  }
  
  #if there is mouse saved in rv, use the new mouse to update it.
  #if there is a mouse saved in rv, still update it if there is a new mouse
  if(is.null(mouse_hover)){
    if(!is.null(new_mouse_hover)){
      mouse_hover = new_mouse_hover
    }
  }
  else if(!is.null(new_mouse_hover)){
    mouse_hover = new_mouse_hover
  }
  rv$colored_bars_hover = mouse_hover
  
  #determine which cluster should be highlighted.
  #use the mouse over the tsne plot if there is no mouse over the bars
  cluster = NULL
  try_tsne = TRUE
  if(!is.null(mouse_hover))
  {
    x = mouse_hover$x
    y = mouse_hover$y
    
    if(!is.null(x))
    {
      if(x > 0 & x < length(dendrogram_leaves) & y > 0 & y < 0.95)
      {
        cluster = dendrogram_leaves[x]
        try_tsne = FALSE
      }
    }
  }
  if(try_tsne) #if the mouse is null for both the colored bars and the module bars, maybe the mouse is over the tsne plot
  {
    cluster = rv$tsne_cluster_hover
  }
  #the cluster will be null if there is no signal from either the colored bars or the tsne plot
  if(!is.null(cluster))
  {
    #set the hover cluster for colored bars so that the tsne plot can react to it.
    #don't set it if the tsne cluster is already the same as the bars cluster,
    #otherwise the tsne plot will react when it doesn't have to
    set_bars_hover = TRUE
    if(!is.null(rv$tsne_cluster_hover))
    {
      if(rv$tsne_cluster_hover == cluster)
      {
        set_bars_hover = FALSE
      }
    }
    if(set_bars_hover)
    {
      rv$colored_bars_cluster_hover = cluster
    }
  }
  else
  {
    #if the cluster from the colored bars is null, save that in rv
    #so that the tsne plot does'nt permanently remember the last cluster from colored bars
    rv$colored_bars_cluster_hover = NULL
  }
  return(cluster)
}

draw_colored_bars = function(input, rv, cluster = NULL){
  
  classes = rv$tree_classes
  tree = rv$cluster_tree
  dendroLeaves = rv$dendrogram_leaves
  orderedColors = rv$cluster_colors_from_dendro
  
  if(is.null(classes)) return()
  if(is.null(dendroLeaves)) return()
  if(is.null(orderedColors)) return()


  #dendroLeaves is a vector with an entry for each sequence. the colors have to be ordered by cluster so that 
  #a value in dendroLeaves (a cluster assignment) can be used to index into orderedColors. 
  #this will populate sequenceColors with a color for each sequence based on it's cluster assignment.
  #ignore sequences with no cluster assignment, since the dendrogram doesn't show these?
  sequenceColors = rep("#00FF00", length(dendroLeaves))  #green sequences are ones that had no cluster assignment
  sequenceColors[dendroLeaves != 0] = orderedColors[dendroLeaves[dendroLeaves != 0]]
  
  par(mar = c(0,4,0,0)) #bottom, left, top, right
  #colored_bars(sequenceColors, y_shift = -1.1, rowLabels = "", y_scale = 1, add = FALSE)
  nbars = length(dendroLeaves)
  plot(x = NULL, xlim = c(1,length(dendroLeaves)), ylim = c(0,1), axes = FALSE, xlab = "", ylab = "")
  #lines(x = c(1,1), y = c(0,1))
  #rect(xleft = 0, xright = nbars, ybottom = 0, ytop = 1, density = -1, col = "red", border = NA)
  xleft = 1:nbars - 1
  xright = 1:nbars
  ybottom = rep(0, nbars)
  ytop = rep(0.95, nbars)

  if(is.null(cluster))
  {
    cluster = which_cluster_to_highlight(input, rv, dendroLeaves)
  }
  if(!is.null(cluster))
  {
    indices = dendroLeaves == cluster
    sequenceColors = gray_out_colors(sequenceColors, hightlight_indices = indices)
    ytop[indices] = 1.1
    ybottom[indices] = -0.1
  }
  
    
  rect(xleft = xleft, ybottom = ybottom, xright = xright, ytop = ytop, 
       density = -1, col = sequenceColors, border = NA)
  
}
#reacts to a change in the significant clusters found by findSigClusters()
drawModuleBars = function(input, rv, cluster = NULL){
  
    
  dendroLeaves = rv$dendrogram_leaves
  modular_clusters = rv$modular_clusters
  
  if(is.null(modular_clusters)) return()
  
  dendroLeaves[dendroLeaves == 0] = NA #dendroLeaves is used for indexing pvals, 0 index will not work
  #because it does not return a value, NA indexing returns NA
  
  #the entries in dendroLeaves are cluster assignments, 
  #so it can be used to index pvals, which has an entry for each cluster
  #pvals = mdrv$crdata$pval[dendroLeaves]
  qvals = rv$igpData$qvals[dendroLeaves]
  grays = 0.1 * qvals #difference in shade will be at most 0.1
  grays = 0.75 + grays #darkest values will be ones with low pvalues (more significant)
  #brightest grays (pvalue == 1) will be 0.85, same as pie chart gray (nonmodular)
  grays[is.na(grays)] = 0.85
  dendroLeaves[is.na(dendroLeaves)] = 0 #set the NAs back to 0 so that gray_out_colors will work
  #(gray_out_colors will fail when comparing dendroLeaves == cluster if there are any NAs)
  
  #color all sequences gray
  moduleColors = rgb(grays,grays,grays)
  
  #highlight the significant sequences in red
  moduleColors[dendroLeaves %in% modular_clusters] = rgb(166,28,28, maxColorValue = 255) #dark red
  #set margins so that it lines up with the bars drawn above
  par(mar = c(2,4,0.05,0)) #bottom, left, top, right
  #colored_bars(moduleColors, add = FALSE, rowLabels = "")
  nbars = length(dendroLeaves)
  plot(x = NULL, xlim = c(1,length(dendroLeaves)), ylim = c(0,1), axes = FALSE, xlab = "", ylab = "")
  
  xleft = 1:nbars - 1
  xright = 1:nbars
  ybottom = rep(0, nbars)
  ytop = rep(1.1, nbars)
  
  if(is.null(cluster))
  {
    cluster = which_cluster_to_highlight(input, rv, dendroLeaves)
  }
  if(!is.null(cluster))
  {
    indices = dendroLeaves == cluster
    moduleColors = gray_out_colors(moduleColors, hightlight_indices = indices)
    ytop[indices] = 1.1
    ybottom[indices] = -0.1
  }
 
  rect(xleft = xleft, ybottom = ybottom, xright = xright, ytop = ytop, 
       density = -1, col = moduleColors, border = NA)
}

draw_interactive_tsne = function(input, rv){
  
  phenovectors = rv$grouped_phenovectors
  cluster_data = rv$grouped_cluster_data
  
  if(is.null(phenovectors)) return()
  
  train_indices = cluster_data$partition == "train"
  train_phenovectors = phenovectors[train_indices,]
  cluster_assignments = cluster_data$cluster[train_indices]
  
  clusters = rownames(rv$centroids)
  cluster_colors = rv$cluster_colors_from_dendro
  if(is.null(cluster_colors)) return()
  color_scheme = input$tsneColorScheme
  if(!is.null(color_scheme))
  {
    if(color_scheme == "mod")
    {
      cluster_colors = ifelse(clusters %in% rv$modular_clusters, 
                              rgb(166,28,28, maxColorValue = 255), rgb(.85,.85,.85))
    }
    else if(color_scheme == "p" | color_scheme == "q")
    {
      if(color_scheme == "p"){
        vals = rv$igpData$pvals
      } else {
        vals = rv$igpData$qvals
      }
      
      color_range = colorRampPalette(c(rgb(.85,.85,.85), rgb(166,28,28, maxColorValue = 255)))(100)
      index = ceiling((1 - vals) * 100)
      index[index == 0] = 1
      cluster_colors = color_range[index]
    }
  }
  
  
  sequenceColors = rep("#00FF00", length(cluster_assignments)) #green sequences are ones that had no cluster assignment
  sequenceColors[cluster_assignments != 0] = cluster_colors[cluster_assignments[cluster_assignments != 0]]
  #sequenceColors = cluster_colors[cluster_assignments] #easier way, might be buggy when there are cluster assignments of 0
  
  #generate the tsne embedding if there isn't one already
  embedding = rv$tsne_embedding
  if(is.null(embedding))
  {
    disable("partitionAndCluster")
    set.seed(131)
    tsn = Rtsne(train_phenovectors, verbose = T, theta = 0.2, max_iter = 750)
    embedding = tsn$Y
    rv$tsne_embedding = embedding
    enable("partitionAndCluster")
  }
  
  #it's necessary to save the hover position of the mouse,
  #because shiny will set it to null after a fraction of a second.
  #use the saved mouse position if there is one,
  #but always prioritize new updates to the mouse position if there are any
  mouse_hover = rv$tsne_hover
  new_mouse_hover = input$tsneHover
  if(is.null(mouse_hover))
  {
    if(!is.null(new_mouse_hover))
    {
      mouse_hover = new_mouse_hover
    }
  }
  else if(!is.null(new_mouse_hover))
  {
    mouse_hover = new_mouse_hover
  }
  rv$tsne_hover = mouse_hover #save the updated position
  
  
  
  
  #there are many conditions to check before highlighting the tsne plot.
  #it's easiest to keep track of with one boolean
  plot_regular = TRUE
  #if none of the conditions involving a mouse over the tsne plot are satisfied,
  #check if there's a cluster highlighted in the colored bars.
  check_colored_bars = TRUE
  if(!is.null(mouse_hover))
  {
    x = mouse_hover$x
    y = mouse_hover$y
    
    if(!is.null(x))
    {
      mouse_dist = sqrt((embedding[,1] - x)^2 + (embedding[,2] - y)^2)
      min_dist = min(mouse_dist)
      if(min_dist < 3)
      {
        index = which.min(mouse_dist)
        cluster = cluster_assignments[index]
        #there is a mouse over a point in the tsne plot, so use that to highlight
        plot_regular = FALSE
        check_colored_bars = FALSE
      }
    }
  }
  #check if there's a cluster highlighted from the colored bars.
  #if there is one, remember that it came from colored bars and not tsne
  #(otherwise tsne will tell colored bars that it has a highlighted cluster,
  #which would be circular and the tsne plot would be highlighted permanently)
  cluster_came_from_coloredbars = FALSE
  if(check_colored_bars)
  {
    if(length(rv$colored_bars_cluster_hover) > 0)
    {
      cluster = rv$colored_bars_cluster_hover
      plot_regular = FALSE
      cluster_came_from_coloredbars = TRUE
    }
  }
  
  #check if there is a cluster selected from the dropdown
  if(plot_regular)
  {
    cluster = input$selectClusterPDF
    if(cluster != "none")
    {
      plot_regular = FALSE
      cluster = unlist(strsplit(cluster, split = " "))[2]
      cluster = as.numeric(cluster)
    }
  }
  
  #setup the plot (same whether there are highlights or not)
  xlims = range(embedding[,1])
  ylims = range(embedding[,2])
  title = paste("t-SNE Map")
  plot(x = NULL, main = title, xlim = xlims, ylim = ylims, 
       bty = "n", xlab = "dim 1", ylab = "dim 2")
  
  dot_size = input$tsneDotSize
  if(plot_regular)
  {
    rv$tsne_cluster_hover = NULL
    points(x = embedding[,1], y = embedding[,2], pch = 19, col = sequenceColors, cex = dot_size)
  }
  else
  {
    #if the highlight cluster comes from colored bars, 
    #tell colored bars that there is no highlight coming from tsne (see above)
    if(cluster_came_from_coloredbars){
      rv$tsne_cluster_hover = NULL
    } else {
      #otherwise remember that there was a highlight coming from tsne so that colored bars can match it
      rv$tsne_cluster_hover = cluster
    }
    
    indices = cluster_assignments == cluster
    sequenceColors = gray_out_colors(sequenceColors, hightlight_indices = indices)
    
    points(x = embedding[,1], y = embedding[,2], pch = 19, col = sequenceColors, cex = dot_size)
    points(x = embedding[indices,1], y = embedding[indices,2], pch = 19, 
           col = sequenceColors[indices], cex = dot_size * 2)
  }

}

draw_tsne_pdf = function(input, rv){
  phenovectors = rv$grouped_phenovectors
  cluster_data = rv$grouped_cluster_data
  
  if(is.null(phenovectors)) return()
  
  train_indices = cluster_data$partition == "train"
  train_phenovectors = phenovectors[train_indices,]
  cluster_assignments = cluster_data$cluster[train_indices]
  
  cluster_colors = rv$cluster_colors_from_dendro
  if(is.null(cluster_colors)) return()
  clusters = rownames(rv$centroids)
  cluster_colors = rv$cluster_colors_from_dendro
  if(is.null(cluster_colors)) return()
  color_scheme = input$tsneColorScheme
  if(!is.null(color_scheme))
  {
    if(color_scheme == "mod")
    {
      cluster_colors = ifelse(clusters %in% rv$modular_clusters, 
                              rgb(166,28,28, maxColorValue = 255), rgb(.85,.85,.85))
    }
    else if(color_scheme == "p" | color_scheme == "q")
    {
      if(color_scheme == "p"){
        vals = rv$igpData$pvals
      } else {
        vals = rv$igpData$qvals
      }
      
      color_range = colorRampPalette(c(rgb(.85,.85,.85), rgb(166,28,28, maxColorValue = 255)))(100)
      index = ceiling((1 - vals) * 100)
      index[index == 0] = 1
      cluster_colors = color_range[index]
    }
  }
  
  
  sequenceColors = rep("#00FF00", length(cluster_assignments)) #green sequences are ones that had no cluster assignment
  sequenceColors[cluster_assignments != 0] = cluster_colors[cluster_assignments[cluster_assignments != 0]]
  #sequenceColors = cluster_colors[cluster_assignments] #easier way, might be buggy when there are cluster assignments of 0
  
  embedding = rv$tsne_embedding
  
  xlims = range(embedding[,1])
  ylims = range(embedding[,2])
  title = paste("t-SNE Map")
  plot(x = NULL, main = title, xlim = xlims, ylim = ylims, 
       bty = "n", xlab = "dim 1", ylab = "dim 2")
  
  dot_size = input$tsneDotSize
  cluster = input$selectClusterPDF
  if(cluster == "none")
  {
    rv$tsne_cluster_hover = NULL
    points(x = embedding[,1], y = embedding[,2], pch = 19, col = sequenceColors, cex = dot_size)
  }
  else
  {
    cluster = unlist(strsplit(cluster, split = " "))[2]
    cluster = as.numeric(cluster)

    indices = cluster_assignments == cluster
    sequenceColors = gray_out_colors(sequenceColors, hightlight_indices = indices)
    
    points(x = embedding[,1], y = embedding[,2], pch = 19, col = sequenceColors, cex = dot_size)
    points(x = embedding[indices,1], y = embedding[indices,2], pch = 19, 
           col = sequenceColors[indices], cex = dot_size*2)
  }
  
}


draw_vertical_pies = function(rv){
  modular_clusters = rv$modular_clusters
  
  if(is.null(modular_clusters)) return()
  
  #MAKING PIE CHARTS IN GGPLOT IS NOT PRETTY...
  
  num_clusters = nrow(isolate(rv$centroids))
  num_modular_clusters = length(modular_clusters)
  num_non_modular_clusters = num_clusters - num_modular_clusters
  clusters = c(num_modular_clusters, num_non_modular_clusters)
  
  #CLUSTER PIE CHART
  cdf = data.frame(clusters = clusters, group = c("modular", "nonmodular"),
                   lab.pos = cumsum(clusters) - 0.5*clusters)
  bar = ggplot(data = cdf, aes(x = "", y = clusters, fill = group)) + geom_bar(stat = "identity", 
                                                                               position = position_stack(reverse = TRUE))
  cpie = bar + coord_polar(theta = "y", start = 0)
  
  cpie = cpie + theme_void() + geom_text(aes(y = lab.pos, label = clusters), 
                                         color = c("white", "black"), fontface = "bold", size = 10)
  cpie = cpie + scale_fill_manual(values = c('nonmodular' = rgb(0.85,0.85,0.85), 
                                             'modular' = rgb(166,28,28, maxColorValue = 255)))
  cpie = cpie + theme(legend.position = "none")
  cpie = cpie + ggtitle("clusters") + theme(plot.title = element_text(face = 'bold', size = 15, hjust = 0.5))
  
  
  #SEQUENCE PIE CHART
  cluster_data = isolate(rv$grouped_cluster_data)
  modular_train = cluster_data[cluster_data$partition == "train",]$modular
  num_modular_seq = sum(modular_train)
  num_non_modular_seq = length(modular_train) - num_modular_seq
  sequences = c(num_modular_seq, num_non_modular_seq)
  
  sdf = data.frame(seq = sequences, group = c("modular", "nonmodular"),
                   lab.pos = cumsum(sequences) - 0.5*sequences)
  bar = ggplot(data = sdf, aes(x = "", y = seq, fill = group)) + geom_bar(stat = "identity",
                                                                          position = position_stack(reverse = TRUE))
  spie = bar + coord_polar(theta = "y", start = 0)
  
  spie = spie + theme_void() + geom_text(aes(y = lab.pos, label = seq),
                                         color = c("white", "black"), fontface = "bold", size = 10)
  spie = spie + scale_fill_manual(values = c('nonmodular' = rgb(0.85, 0.85, 0.85),
                                             'modular' = rgb(166,28,28, maxColorValue = 255)))
  spie = spie + theme(legend.position = 'bottom', legend.title = element_blank(), 
                      legend.text = element_text(face = 'bold', size = 15), legend.direction = 'vertical')
  spie = spie + ggtitle("sequences") + theme(plot.title = element_text(face = 'bold', size = 15, hjust = 0.5))
  
  grid.arrange(cpie, spie, nrow = 2, heights = c(1.4,2))
}

draw_example_3d = function(input, rv, cluster_temporal, seq, big_grid_id = NULL, pdf = FALSE){
  file = as.numeric(cluster_temporal$file[seq])
  start = as.numeric(cluster_temporal$startRow[seq])
  end = as.numeric(cluster_temporal$endRow[seq])
  duration = as.numeric(cluster_temporal$duration[seq])
  order = as.numeric(cluster_temporal$order[seq])
  phase = cluster_temporal$phase[seq]
  
  file_data = rv$inputdata[[file]]
  x = file_data[[rv$movement[1]]]
  y = file_data[[rv$movement[2]]]
  t = file_data[[rv$recordingTime]]
  
  xlims = range(x)
  ylims = range(y)
  
  seq_indices = start:end
  x = x[seq_indices]
  y = y[seq_indices]
  t = t[seq_indices]
  zlims = range(t)
  
  # colors = colorRampPalette(c("red", "blue"))(length(x))
  
  if(duration > 60)
  {
    duration = round(duration / 60, digits = 1)
    duration = paste(duration, "minutes")
  }
  else
  {
    duration = round(duration, digits = 1)
    duration = paste(duration, "seconds")
  }
  
  if(is.null(big_grid_id))
  {
    title = paste("file ", file, ", sequence ", order, "\n", phase, " (", duration, ")", sep = "")
  }
  else
  {
    title = paste("(", big_grid_id, ") ", "file ", file, ", sequence ", order, " (", duration, ")", sep = "")
  }
  
  
  theta = input$theta
  phi = input$phi
  line_width = input$scatterLineWidth * 2
  box_type = input$scatterBoxType
  if(is.null(theta) | is.null(phi) | is.null(line_width) | is.null(box_type))
  {
    theta = 45; phi = 20; line_width = 4
    colors = colorRampPalette(c("red", "blue"))(length(x))
    box_type = "b"
  }
  else
  {
    
    if(input$scatterColorType == "main / highlight")
    {
      #colors = rep(input$highlightColor, length(x))
      colors = colorRampPalette(c("red", "blue"))(length(x))
    }
    else if(input$scatterColorType == "gradient")
    {
      if(is.null(input$scatterColorGradient)) return()
      palette = switch (input$scatterColorGradient,
                        "rainbow" = rainbow,
                        "magma" = magma,
                        "viridis" = viridis,
                        "heat" = heat.colors,
                        "two-color" = {
                          if(is.null(input$color1) | is.null(input$color2)) return()
                          colorRampPalette(c(input$color1, input$color2))
                        }
      )
      colors = palette(length(x))
    }
    else if(input$scatterColorType == "velocity")
    {
      if(is.null(input$slowColor)) return()
      
      color_range = colorRampPalette(c(input$slowColor, input$fastColor))(40)
      
      dif_x = diff(x)
      dif_y = diff(y)
      speed = sqrt(dif_x^2 + dif_y^2)
      
      #index into the color palette using the proportion of max speed (half max for aesthetics)
      fastest = max(speed) / 2
      speed = floor(40 * speed / fastest) + 1 
      speed[speed > 40] = 40
      colors = color_range[speed]
    }
  }
  
  scatter3D(x,y,t, phi = phi, theta = theta, bty = box_type,
            type = "l", lwd = line_width, colkey = FALSE, col = colors,
            xlim = xlims, ylim = ylims, zlim = zlims,
            ticktype = "simple", main = title, zlab = "time")
}

draw_examples_grid = function(input, rv){
  {
    cluster = rv$selected_cluster
    if(is.null(cluster)) return()
    
    paths_page = rv$paths_page
    if(is.null(paths_page))
    {
      rv$paths_page = paths_page = 1
      disable("pathsPageLeft")
    }
    
    phenovectors = rv$grouped_phenovectors
    cluster_data = rv$grouped_cluster_data
    temporal_data = rv$grouped_temporal_data
    centroids = rv$centroids
    
    cluster_indices = cluster_data$cluster == cluster
    cluster_sequences = phenovectors[cluster_indices,]
    cluster_temporal = temporal_data[cluster_indices,]
    cluster_centroid = as.matrix(centroids[cluster,])
    
    dists = squared_dist_between_cols(cluster_centroid, t(cluster_sequences))
    closest = order(dists)
    
    #create 4x4 grid of sequence plots
    ui = list()
    for(row in 0:2)
    {
      list_name = paste("row", row, sep = "_")
      ui[[list_name]] = fluidRow(
        #evaluate locally, otherwise row will always be 3 (last value)
        local({
          row_local = row
          renderUI({
            cols = list()
            for(col in 1:4)
            {
              cols[[col]] = column(
                width = 3, style = "padding:0px;",
                #evaluate locally, otherwise col will always be 4 (last value)
                local({
                  col_local = col
                  renderPlot(height = 250, {
                    show_index = (paths_page - 1) * 12 + row_local * 4 + col_local
                    if(show_index > length(closest)) return()
                    if(show_index < 1) return()
                    
                    margins = c(0,0,2.1,0)
                    par(mar = margins)
                    draw_example_3d(input, rv, cluster_temporal, closest[show_index], show_index)
                  })
                })
              )
            }
            cols
          })
        })
        
      )
    }
    
    ui
    
  }
}

draw_examples_pdf = function(input, rv){
  cluster = rv$selected_cluster
  if(is.null(cluster)) return()
  
  paths_page = rv$paths_page
  if(is.null(paths_page))
  {
    rv$paths_page = paths_page = 1
    disable("pathsPageLeft")
  }
  
  phenovectors = rv$grouped_phenovectors
  cluster_data = rv$grouped_cluster_data
  temporal_data = rv$grouped_temporal_data
  centroids = rv$centroids
  
  cluster_indices = cluster_data$cluster == cluster
  cluster_sequences = phenovectors[cluster_indices,]
  cluster_temporal = temporal_data[cluster_indices,]
  cluster_centroid = as.matrix(centroids[cluster,])
  
  dists = squared_dist_between_cols(cluster_centroid, t(cluster_sequences))
  closest = order(dists)
  
  #create 3x4 grid of sequence plots
  layout_mat = matrix(1:12, nrow = 3, byrow = TRUE)
  layout(layout_mat)
  
  for(row in 0:2)
  {
    for(col in 1:4)
    {
      show_index = (paths_page - 1) * 12 + row * 4 + col
      if(show_index > length(closest)) return()
      if(show_index < 1) return()
      
      margins = c(0,0,2.1,0)
      par(mar = margins)
      draw_example_3d(input, rv, cluster_temporal, closest[show_index], show_index)
    }
  }

}

#draws a heatmap with good looking margins and responds to settings from UI
drawHeatMap = function(centroids, settings, title, labelPrefix = "cluster", file = NULL){
  if("scale heatmap" %in% settings){
    scale = 'column'
  } else {
    scale = 'none'
  }
  
  rows = nrow(centroids)
  #nrow returns null if centroids is a single vector.
  #pheatmap can't show a heatmap with one row
  if(is.null(rows)) return(NULL)
  if(rows == 0) return(NULL)
  
  #height of the text at the bottom of the heatmap should depend on the longest feature name
  vertical_text_margin = max(nchar(colnames(centroids))) * 8 + 75

  colors = viridis(9)
  #if the height is linear in the number of rows, the heatmap will be way to small or way too big.
  #a large sqrt term and a small linear term looks okay
  cellheight = 100 / sqrt(rows) + 5
  height = cellheight * rows + vertical_text_margin
  
  #remove columns that have only one unique value so that 'scale' works
  #this should rarely be needed if ever
  rem = c()
  for(i in 1:ncol(centroids)){
    d = diff(centroids[,i])
    if(!any(d > 0)){
      rem = c(rem, i)
    }
  }
  if(length(rem) > 0){
    centroids = centroids[,-rem]
  }
  
  rownames(centroids) = paste(labelPrefix, rownames(centroids))
  
  #cap extreme outliers (4 standard deviations)
  if("cap outliers" %in% settings){
    m = mean(centroids)
    sdv = sd(centroids)
    extreme_min = m - 4*sdv
    extreme_max = m + 4*sdv
    centroids[centroids > extreme_max] = extreme_max
    centroids[centroids < extreme_min] = extreme_min
  }
  
  #show plot in shiny
  if(is.null(file)){
    if(rows > 2500){
      return(HTML("plot is too large"))
    }
    renderPlot(height = height, {
      pheatmap(centroids, scale = scale, color = colors, main = title,
               border_color = 'gray', cellheight = cellheight)
    })
  }
  #save to PDF
  else
  {
    horiz_text_margin = max(nchar(rownames(centroids))) * 8 + 150
    width = min(cellheight, 25) * ncol(centroids) + horiz_text_margin
    pdf(file, height = height/50, width = width/50)
    pheatmap(centroids, scale = scale, color = colors, main = title,
            border_color = 'gray', cellheight = cellheight)
    dev.off()
  }
  
  
}

draw_igp_distribution = function(input, rv){
  selected_cluster = input$viewIGPforCluster
  
  if(is.null(selected_cluster)) return()
  
  selected_cluster = gsub("cluster|module", "", selected_cluster)
  selected_cluster = as.numeric(selected_cluster)
  #BUG FIX - selected cluster of "1" does not mean row 1 in the igp data -
  #row 1 may belong to cluster "0" if there were unassigned sequences
  clusters = as.numeric(rownames(rv$centroids))
  cluster_index = which(clusters == selected_cluster)
  
  perm_igp = rv$all_permutation_results_igp
  perm_size = rv$all_permutation_results_size
  
  igpData = rv$igpData
  modular_clusters = rv$modular_clusters
  
  cluster_size = igpData$size[cluster_index]
  actual_igp = igpData$igp[cluster_index]
  actual_igp = round(actual_igp, digits = 3)
  pval = igpData$pvals[cluster_index]
  pval = round(pval, digits = 5)
  prefix = ifelse(selected_cluster %in% modular_clusters, "module", "cluster")
  
  same_size = perm_size == cluster_size
  igp_distribution = perm_igp[same_size]
  
  title = paste("IGP scores for clusters of size", cluster_size)
  ylabel = paste("number of permuted clusters (", length(igp_distribution), " total)", sep = "")
  
  hst = hist(igp_distribution, plot = FALSE)
  counts = hst$counts
  mids = hst$mids
  ymax = max(counts) * 1.15
  closest_bin = which.min(abs(mids - actual_igp))
  cell_height = counts[closest_bin]
  text_ypos = cell_height * 2.3
  text_ypos = min(text_ypos, ymax) #the text doesn't have to be 2x higher than the plot
  text_ypos = max(text_ypos, ymax * 0.7) #cap the pos below
  xmax = max(1.15, actual_igp * 1.15) #red line should be in the window
  ymax = max(ymax, text_ypos * 1.2) #raise the height if the text is high up
  
  hist(igp_distribution, main = title, ylab = ylabel, xlab = "IGP score", 
       xlim = c(-0.15, xmax), ylim = c(0, ymax))
  lines(x = c(actual_igp, actual_igp), y = c(0, text_ypos * 0.8), col = "red", lwd = 4)
  txt = paste("P = ", pval, "\nobserved IGP score of ", actual_igp, "\nfor ", prefix, " ", selected_cluster, sep = "")
  text(x = actual_igp, y = text_ypos, labels = txt, col = "red")
}
############################################################
############################################################

#displays the controls for partitioning and clustering the data
regularProgressionUI = function(rv){
  ui = list()
   
  ui[["clust.settings"]] = renderUI({
    HTML(paste("link: ", rv$clustMethod, ", ",
               "min: ", rv$minClustSize, ", ",
               "cut: ", rv$treeCutMethod, ", ",
               "split: ", rv$deepSplit, ', ',
               'seed: ', rv$cluster_seed, sep = "")
    )
  })
    
  # renderUI({
  #   HTML(paste("cluster method:", rv$clustMethod, "</br>",
  #              "min cluster size:", rv$minClustSize, "</br>",
  #              "tree cut method:", rv$treeCutMethod, "</br>",
  #              "deepSplit setting:", rv$deepSplit, "</br>")
  #   )
  # })
  
  ui[["newline1"]] = br()
  # ui[["partition.label"]] = renderText("partition data into train / test sets")
  # ui[["partition.slider"]] = sliderInput(inputId = "trainsplit", label = "training data split",
  #             min = 0.1, max = 0.9, value = 0.5, width = "100%")
  ui[["balance.input"]] = renderUI({
    ch = colnames(rv$metaData)
    select = rv$balance_factors
    if(is.null(select)) select = character(0)
    selectInput(inputId = "balance", label = "balance partition by:", multiple = TRUE, 
                choices = ch, width = "100%", selected = select)
  })
  ui[["action.button"]] = actionButton(inputId = "partitionAndCluster", label = "find clusters", width = '100%')
  ui
}


igpTestUI = function(rv){
  ui = list()
  ui[["message1"]] = renderText("In-Group Proportion (IGP):")
  # ui[["perm.num"]] = div(
  #   style = "display: inline-block; vertical-align:top;",
  #   numericInput(inputId = "igpperm", label = "permutations", value = 100, width = 150)
  # )
  # ui[["igp.button"]] = div(
  #   style = "display: inline-block; vertical-align:top; padding-top: 25px",
  #   actionButton(inputId = "igpbutton", label = "IGP validation")
  # )
  
  ui[["perm.num"]] = numericInput(inputId = "igpPermNum", label = "permutations", value = 100, width = '100%')
  ui[["igp.button"]] = actionButton(inputId = "igpbutton", label = "run permutation test", width = '100%')
  ui[["hr"]] = hr()
  # ui[["or"]] = div(style = "text-align: center;", "-or-")
  # ui[["message2"]] = renderText("upload IGP results (R object) computed on another system:")
  # ui[["upload"]] = fileInput(inputId = "igpResultsFile", label = NULL)
  ui
}


modServer = function(input, output, session, rv){
  
  observeEvent(input$saveButton5, {
    disable("saveButton5")
    rv$save_app_data(rv)
    enable("saveButton5")
  })
  
  #reacts to the 'find clusters' button
  observeEvent(input$partitionAndCluster, {
    disable("partitionAndCluster")
    partition_and_cluster(input, rv)
    #any previous IGP permutation testing is now invalid
    rv$modular_clusters = NULL #invalidate the second set of colored bars
    rv$igp_finished = FALSE
    rv$all_permutation_results_size = NULL
    rv$all_permutation_results_igp = NULL
    #tsne embedding should be invalidated if there is a new partition
    rv$tsne_embedding = NULL
    #transition analysis is now invalid
    rv$all_transition_analysis = NULL
    #enable button after dendrogram is made
    enable("partitionAndCluster")
  })
  #reacts to the igp test button
  observeEvent(input$igpbutton, {
    disable("igpbutton")
    igpClusterValidity(input, rv)
    #mdrv$igpFinished = TRUE
    rv$igp_finished = TRUE
    rv$modules_found = TRUE
    enable("igpbutton")
  })
  #reacts to the fdr slider
  observeEvent(input$FDR, {
    if(rv$igp_finished){
      findSigClusters(input, rv)
    }
  })
  
  observeEvent(input$balance, {
    rv$balance_factors = input$balance
  })
  
  observeEvent(input$pathsPageLeft, {
    
    paths_page = rv$paths_page - 1
    if(paths_page == 1)
    {
      disable("pathsPageLeft")
    }
    enable("pathsPageRight")
    rv$paths_page = paths_page
    
  })
  observeEvent(input$pathsPageRight, {
    
    cluster_data = rv$grouped_cluster_data
    cluster = rv$selected_cluster
    if(is.null(cluster)) return()
    
    cluster_indices = cluster_data$cluster == cluster
    num_sequences = sum(cluster_indices)
    
    paths_page = rv$paths_page + 1
    
    max_seq = paths_page * 12
    if(max_seq >= num_sequences)
    {
      disable("pathsPageRight")
    }
    if(paths_page > 1)
    {
      enable("pathsPageLeft")
    }
    
    rv$paths_page = paths_page
  })
  
  observeEvent(input$selectCluster, {
    rv$selected_cluster = input$selectCluster
    rv$paths_page = 1
    disable("pathsPageLeft")
    
    cluster_data = rv$grouped_cluster_data
    cluster = rv$selected_cluster
    if(is.null(cluster)) return()
    
    cluster_indices = cluster_data$cluster == cluster
    num_sequences = sum(cluster_indices)

    max_seq = rv$paths_page * 12
    if(max_seq >= num_sequences)
    {
      disable("pathsPageRight")
    }
    else
    {
      enable("pathsPageRight")
    }
    
  })
  
  #when the user hovers over either colored bars or tsne, 
  #save which cluster they are hovering over
  observeEvent(rv$colored_bars_cluster_hover, {
    rv$selected_cluster = rv$colored_bars_cluster_hover
  })
  observeEvent(rv$tsne_cluster_hover, {
    rv$selected_cluster = rv$tsne_cluster_hover
  })
  
  observeEvent(input$tsneClick, {
    if(!is.null(input$tsneClick))
    updateTabsetPanel(session, "modTabset", selected = "clusters")
  })
  observeEvent(input$coloredBarsClick, {
    if(!is.null(input$coloredBarsClick))
      updateTabsetPanel(session, "modTabset", selected = "clusters")
  })
  observeEvent(input$moduleBarsClick, {
    if(!is.null(input$moduleBarsClick))
      updateTabsetPanel(session, "modTabset", selected = "clusters")
  })
  
  # observe({
  #   tsn = input$tsneClick
  #   cb = input$coloredBarsClick
  #   mb = input$moduleBarsClick
  #   print(tsn)
  #   print(cb)
  #   print(mb)
  #   # jscode <- "shinyjs.toTop = function() {document.body.scrollTop = 0;}"
  #   # extendShinyjs(text = jscode)
  #   # js$toTop()
  #   updateTabsetPanel(session, "modTabset", selected = "clusters")
  # })
  
  #PLOT OUTPUTS
  ############################################################ 
  output$dendrogram = renderPlot(height = 385,{
    disable("partitionAndCluster")
    drawDendrogram(input, rv)
    #enable the button after everything is drawn
    enable("partitionAndCluster")
  })
  output$coloredBars = renderPlot(height = 75, {
    draw_colored_bars(input, rv)
  })
  output$moduleBars = renderPlot(height = 95, {
    if(!rv$igp_finished) return()
    drawModuleBars(input, rv)
  })
  output$interactiveTsne = renderPlot(height = 500, {
    draw_interactive_tsne(input, rv)
  })
  ############################################################ 
  
  ############### download data
  ############################################################ 
  observeEvent(input$downloadDialogue, {
    download_dialoge(rv)
  })
  output$phenovectorDownload = phenovector_download_handler(input, rv)
  output$clusterDownload = cluster_download_handler(input, rv)
  output$temporalDownload = temporal_download_handler(input, rv)
  output$metaDownload = meta_download_handler(input, rv)
  output$centroidDownload = centroids_download_handler(input, rv)
  output$igpDownload = igp_download_handler(input, rv)
  #download plots
  output$modHeatmapPDF = mod_heatmap_download_handler(input, rv)
  output$nonmodHeatmapPDF = nonmod_heatmap_download_handler(input, rv)
  output$seqHeatmapPDF = seq_heatmap_download_handler(input, rv)
  output$dendroPDF = dendro_download_handler(input, rv)
  output$igpPDF = igp_distr_download_handler(input, rv)
  output$tsnePDF = tsne_pdf_download_handler(input, rv)
  output$piePDF = pie_pdf_download_handler(input, rv)
  output$pathsPDF = examples_pdf_download_handler(input, rv)
  ############################################################

  output$modBody = renderUI({
    
    sidebarLayout(
      sidebarPanel(
        width = 2,
        renderUI({
          if(rv$pruned){
            regularProgressionUI(rv)
          }
        }),
        br(),
        renderUI({
          if(!is.null(rv$grouped_phenovectors))
          {
            actionButton(inputId = "downloadDialogue", label = "download data", icon = icon("chevron-right"),
                         style ="background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;" )
          }
          
        }),
        hr(),
        renderUI({
          if(!is.null(rv$cluster_tree))
          {
            igpTestUI(rv)
          }
        }),
        renderUI({
          if(rv$igp_finished)
          { 
            sliderInput(inputId = "FDR", label = "false-discovery-rate:", min = 0, max = 0.5, value = 0.1)
          }
        }),
        actionButton(inputId = "saveButton5", label = "save progress", 
                     style = rv$blue_button_style, icon = icon("save")),
        br(),br(),
        renderUI({
          if(is.null(rv$igp_finished)) return()
          actionButton(inputId = "moduleNext", label = "next", 
                       style = rv$blue_button_style, icon = icon("step-forward"))
        })
      ),
      mainPanel(
        width = 10,
        tabsetPanel(
          id = "modTabset",
          tabPanel(
            title = "clustering",
            fluidRow(
              column(
                width = 10, style = "padding: 0px;",
                withSpinner(color = "blue",
                  plotOutput(outputId = "dendrogram", height = 385)
                ),
                plotOutput(outputId = "coloredBars", height = 75, 
                           hover = hoverOpts(id = "coloredBarsHover", delay = 40, clip = FALSE, nullOutside = FALSE),
                           click = "coloredBarsClick"),
                plotOutput(outputId = "moduleBars", height = 95, 
                           hover = hoverOpts(id = "moduleBarsHover", delay = 40, clip = FALSE, nullOutside = FALSE),
                           click = "moduleBarsClick")
              ),
              column(
                width = 2, #br(),br(),br(),
                checkboxInput(inputId = "showDendro", label = "show dendrogram", value = FALSE), br(),
                renderPlot({
                  if(is.null(rv$modular_clusters)) return()
                  draw_vertical_pies(rv)
                }), br(),
                renderUI({
                  if(is.null(rv$modular_clusters)) return()
                  downloadButton(outputId = "piePDF", label = "pie PDF", style = rv$blue_button_style)
                })
              )
            ),
            fluidRow(
              column(width = 1),
              column(
                width = 9,
                renderUI({
                  cluster = rv$selected_cluster
                  if(is.null(cluster)) return(HTML(""))
                  string = ifelse(cluster %in% rv$modular_clusters, #166,28,28
                                  '<font color = "#A61C1C">module ', '<font color = "black">cluster ')
                  
                  string = paste("<b>",string, cluster, "</font>", sep = "", "</b>")
                  cluster_data = rv$grouped_cluster_data
                  sequence_indices = cluster_data$cluster == cluster
                  sequences = cluster_data[sequence_indices,]
                  train_indices = sequences$partition == "train"
                  
                  num_train = sum(train_indices)
                  num_test = sum(!train_indices)
                  string = paste(string, ": ", num_train, " training sequences, ", num_test, " test sequences.")
                  
                  igp_data = rv$igpData
                  if(!is.null(igp_data))
                  {
                    pvals = igp_data$pvals
                    qvals = igp_data$qvals
                    index = rownames(igp_data) == cluster
                    p = round(pvals[index], digits = 4)
                    q = round(qvals[index], digits = 4)
                    
                    string = paste(string, "   <b>p</b> = ", p, ", <b>q</b> = ", q, sep = "")
                  }
                  
                  HTML(string)
                  
                })
              )
            ),
            fluidRow(
              column(
                width = 9,
                plotOutput(outputId = "interactiveTsne", height = 500,
                           hover = hoverOpts(id = "tsneHover", delay = 40, clip = FALSE, nullOutside = FALSE),
                           click = "tsneClick")
              ),
              column(
                width = 3, style = "padding: 0px",
                renderUI({
                  cluster = rv$selected_cluster
                  if(is.null(cluster)) return()
                  
                  phenovectors = rv$grouped_phenovectors
                  cluster_data = rv$grouped_cluster_data
                  temporal_data = rv$grouped_temporal_data
                  centroids = rv$centroids
                  
                  cluster_indices = cluster_data$cluster == cluster
                  cluster_sequences = phenovectors[cluster_indices,]
                  cluster_temporal = temporal_data[cluster_indices,]
                  cluster_centroid = as.matrix(centroids[rownames(centroids) == cluster,])
                  
                  dists = squared_dist_between_cols(cluster_centroid, t(cluster_sequences))
                  ord = order(dists)
                  closest = ord[1]
                  closest2 = ord[2]
                  
                  ui = list()
                  ui[["pic1"]] = fluidRow(
                    renderPlot(height = 200, {
                      margins = c(0,0,2.1,0)
                      par(mar = margins)
                      draw_example_3d(input, rv, cluster_temporal, closest)
                    })
                  )
                  ui[["br2"]] = br()
                  ui[["pic2"]] = fluidRow(
                    renderPlot(height = 200, {
                      margins = c(0,0,2.1,0)
                      par(mar = margins)
                      draw_example_3d(input, rv, cluster_temporal, closest2)
                    })
                  )
                  ui
                  
                })
              )
            ),
            fluidRow(
              column(width = 1),
              column(
                width = 2,
                renderUI({
                  if(is.null(rv$tsne_embedding)) return()
                  
                  clusters = rownames(isolate(rv$centroids))
                  modular = clusters %in% rv$modular_clusters
                  prefix = ifelse(modular, "module", "cluster")
                  ch = c("none",paste(prefix, clusters))
                  selectInput(inputId = "selectClusterPDF",label = "highlight cluster", 
                              choices = ch, selected = "none", width = '100%')
                })
              ),
              column(
                width = 3,
                renderUI({
                  if(is.null(rv$tsne_embedding)) return()
                  ch = c("dend", "mod", "tt", "p", "q")
                  names(ch) = c("dendrogram colors", "modular / non-modular", "train / test", "p-value", "q-value")
                  selectInput(inputId = "tsneColorScheme", label = "color by", choices = ch)
                })
              ),
              column(
                width = 2,
                renderUI({
                  if(is.null(rv$tsne_embedding)) return()
                  numericInput(inputId = "tsneDotSize", label = "dot size", 
                               min = 0.25, max = 3, step = 0.25, value = 1)
                })
              )
            ),
            fluidRow(
              column(width = 1),
              column(
                width = 3,
                renderUI({
                  if(is.null(rv$dendrogram_leaves)) return()
                  downloadButton(outputId = "dendroPDF", label = "dendrogram PDF", style = rv$blue_button_style)
                })
              ),
              column(
                width = 3,
                renderUI({
                  if(is.null(rv$tsne_embedding)) return()
                  downloadButton(outputId = "tsnePDF", label = "t-SNE PDF", style = rv$blue_button_style)
                })
              ),
              br(),br(),br(),br(),br(),br(),br(),br(),br(),br()
            )
          ),
          # tabPanel(
          #   title = "heatmaps",
          #   br(),
          #   tabsetPanel(
          #     tabPanel(
          #       title = "modular",
          #       
          #       fluidRow(
          #         column(
          #           width = 2,
          #           br(),
          #           checkboxGroupInput(inputId = "modHeatmapSettings", label = NULL,
          #                              choices = c("scale heatmap", "cap outliers"))
          #         ),
          #         column(
          #           width = 4,
          #           br(),
          #           downloadButton(outputId = "modHeatmapPDF", label = "download PDF",
          #                          style ="background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%")
          #         )
          #       ),
          #       renderUI({
          #         centroids = isolate(rv$centroids)
          #         modules = rv$modular_clusters
          #         centroids = centroids[rownames(centroids) %in% modules,]
          #         ui = list()
          #         ui[["heatmap"]] = drawHeatMap(centroids, input$modHeatmapSettings, "centroids for modular clusters")
          #         ui
          #       })
          #     ),
          #     tabPanel(
          #       title = "non-modular",
          #       fluidRow(
          #         column(
          #           width = 2,
          #           br(),
          #           checkboxGroupInput(inputId = "nonmodHeatmapSettings", label = NULL,
          #                              choices = c("scale heatmap", "cap outliers"))
          #         ),
          #         column(
          #           width = 4,
          #           br(),
          #           downloadButton(outputId = "nonmodHeatmapPDF", label = "download PDF",
          #                          style ="background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;")
          #         )
          #       ),
          #       renderUI({
          #         centroids = isolate(rv$centroids)
          #         modules = rv$modular_clusters
          #         centroids = centroids[!(rownames(centroids) %in% modules),]
          #         ui = list()
          #         ui[["heatmap"]] = drawHeatMap(centroids, input$nonmodHeatmapSettings, "centroids for non-modular clusters")
          #         ui
          #       })
          #     ),
          #     tabPanel(
          #       title = "all sequences",
          #       fluidRow(
          #         column(
          #           width = 2,
          #           br(),
          #           checkboxGroupInput(inputId = "seqHeatmapSettings", label = NULL,
          #                              choices = c("scale heatmap", "cap outliers"))
          #         ),
          #         column(
          #           width = 4,
          #           br(),
          #           downloadButton(outputId = "seqHeatmapPDF", label = "download PDF",
          #                          style ="background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;")
          #         )
          #       ),
          #       
          #       renderUI({
          #         ui = list()
          #         ui[["heatmap"]] = drawHeatMap(rv$filteredpv, input$seqHeatmapSettings, "phenovectors for all sequences",
          #                                       labelPrefix = NULL)
          #         ui
          #       })
          #     )
          #   )
          # ),
          tabPanel(
            title = "clusters",
            fluidRow(
              column(
                width = 2,
                renderUI({
                  if(is.null(rv$centroids)) return()
                  
                  clusters = rownames(isolate(rv$centroids))
                  modular = clusters %in% rv$modular_clusters
                  prefix = ifelse(modular, "module", "cluster")
                  ch = clusters
                  names(ch) = paste(prefix, clusters)
                  
                  select = rv$selected_cluster
                  if(is.null(select)) select = 1
                  
                  selectInput(inputId = "selectCluster",label = "select cluster", 
                              choices = ch, width = '100%', selected = select)
                })
              ),
              column(
                width = 10,
                renderUI({
                  cluster = rv$selected_cluster
                  if(is.null(cluster)) return()
                  #get data from rv
                  cluster_data = rv$grouped_cluster_data
                  phenovectors = rv$grouped_phenovectors
                  temporal_data = rv$grouped_temporal_data
                  centroids = rv$centroids
                  #select data for this cluster
                  cluster_indices = cluster_data$cluster == cluster
                  cluster_data = cluster_data[cluster_indices,]
                  cluster_sequences = phenovectors[cluster_indices,]
                  temporal_data = temporal_data[cluster_indices,]
                  cluster_centroid = as.matrix(centroids[rownames(centroids) == cluster,])
                  #sort sequences based on distance to centroids
                  dists = squared_dist_between_cols(cluster_centroid, t(cluster_sequences))
                  re_order = order(dists)
                  cluster_data = cluster_data[re_order,]
                  cluster_sequences = cluster_sequences[re_order,]
                  temporal_data = temporal_data[re_order,]
                  #save sorted data into rv so that the other UI elements can use them easily
                  rv$sorted_cluster_data = cluster_data
                  rv$sorted_cluster_sequences = cluster_sequences
                  rv$sorted_cluster_temporal = temporal_data
                  
                  train_indices = cluster_data$partition == "train"

                  ch = 1:nrow(cluster_data)
                  partition = ifelse(train_indices, "(train)", "(test)")
                  names(ch) = paste(ch, ") ", rownames(cluster_data), " ", partition, sep = "")
                  selectInput(inputId = "selectSequence", label = "select sequence",
                              choices = ch, width = '100%')
                })
              )
            ),
            fluidRow(
              column(
                width = 9,
                renderPlot(height = 300, {
                  #get data from rv
                  cluster = rv$selected_cluster
                  centroids = rv$centroids
                  
                  cluster_centroid = as.matrix(centroids[rownames(centroids) == cluster,])
                  
                  cluster_phenovectors = rv$sorted_cluster_sequences
                  
                  #determine a color scale based on center and spread
                  #(of the entire centroids matrix so that comparing centroid colors makes sense)
                  mn = mean(centroids)
                  stddev = sd(centroids)
                  color_range = viridis(100)
                  #assign colors to the cluster centroid
                  centroid = centroids[rownames(centroids) == cluster,]
                  norm_centroid = (centroid - mn) / stddev
                  cent_color_indices = ceiling(norm_centroid * 30 + 50)
                  cent_color_indices[cent_color_indices <= 0] = 1
                  cent_color_indices[cent_color_indices > 100] = 100
                  cent_colors = color_range[cent_color_indices]
                  #assign colors to the sequence pv using the same scale
                  seq = as.numeric(input$selectSequence)
                  seq_pv = cluster_phenovectors[seq,]
                  norm_sequence = (seq_pv - mn) / stddev
                  seq_color_indices = ceiling(norm_sequence * 30 + 50)
                  seq_color_indices[seq_color_indices <= 0] = 1
                  seq_color_indices[seq_color_indices > 100] = 100
                  seq_colors = color_range[seq_color_indices]
                  
                  
                  features = colnames(centroids)
                  nfeatures = length(features)
                  heat_offset_left = ceiling(nfeatures * 0.22)
                  width = nfeatures + heat_offset_left + 1
                  
                  par(mar = c(0,0,0,0)) #bottom, left, top, right
                  plot(x = NULL, xlim = c(0, width), ylim = c(7,0), 
                       xaxt = "n", yaxt = "n", xlab = "", ylab = "", bty = "n")
                  
                  xleft = 1:nfeatures + heat_offset_left
                  xright = xleft + 1
                  ytop = rep(4.5, nfeatures)
                  ybottom = ytop + 0.75
                  rect(xleft = xleft, xright = xright, ytop = ytop, ybottom = ybottom, 
                       col = cent_colors, border = NA)
                  
                  rect(xleft = xleft, xright = xright, ytop = ybottom + 0.15, ybottom = ybottom + .75 + .15, 
                       col = seq_colors, border = NA)
                  
                  
                  features = paste(features, " ")
                  text_size = min(1.25, 36 / max(nchar(features)))
                  text_size_nfeats = 20 / nfeatures
                  #text_size = mean(c(text_size, text_size_nfeats))
                  text_x = xleft + 0.5
                  text(x = text_x, y = ytop, labels = features, srt = -45, 
                       adj = c(1, 0.5), cex = text_size)
                  
                  prefix = ifelse(cluster %in% rv$modular_clusters, "module", "cluster")
                  label = paste(prefix, cluster, "centroid")
                  text(x = heat_offset_left + 0.5, y = ytop + 0.375, labels = label, 
                       adj = c(1, 0.5), cex = text_size)
                  label = paste("sequence", seq, "phenovector")
                  text(x = heat_offset_left + 0.5, y = ybottom + 0.375 + 0.15, labels = label, 
                       adj = c(1, 0.5), cex = text_size)
                  
                  
                })
              ),
              column(
                width = 3, br(),br(),
                renderUI({
                  #get data from rv
                  cluster = rv$selected_cluster
                  temporal_data = rv$sorted_cluster_temporal
                  #rownames(temporal_data) = NULL
                  duration = mean(as.numeric(temporal_data$duration))
                  start_time = mean(as.numeric(temporal_data$startTime))
                  if(duration > 60)
                  {
                    duration = round(duration / 60, digits = 1)
                    duration = paste(duration, "minutes")
                  }
                  else
                  {
                    duration = round(duration, digits = 1)
                    duration = paste(duration, "seconds")
                  }
                  txt = paste("average duration:", duration)
                  h5(txt)
                }),
                renderUI({
                  #get data from rv
                  cluster = rv$selected_cluster
                  temporal_data = rv$sorted_cluster_temporal
                  #rownames(temporal_data) = NULL
                  start_time = mean(as.numeric(temporal_data$startTime))
                  if(start_time > 60)
                  {
                    start_time = round(start_time / 60, digits = 1)
                    start_time = paste(start_time, "minutes")
                  }
                  else
                  {
                    start_time = round(start_time, digits = 1)
                    start_time = paste(start_time, "seconds")
                  }
                  txt = paste("average start time:", start_time)
                  h5(txt)
                })
              )
            ),
            tabsetPanel(
              tabPanel(
                title = "paths", 
                br(),
                fluidRow(
                  column(
                    width = 4,
                    div(
                      style = "display: inline-block; padding-top: 10px;",
                      renderUI({
                        cluster_data = rv$grouped_cluster_data
                        cluster = rv$selected_cluster
                        if(is.null(cluster)) return()
                        
                        cluster_indices = cluster_data$cluster == cluster
                        num_sequences = sum(cluster_indices)
                        num_pages = ceiling(num_sequences / 12)
                        
                        paths_page = rv$paths_page
                        HTML(paste("page", paths_page, "/", num_pages))
                        
                      })
                    ),
                    div(
                      style = "display: inline-block;",
                      actionButton(inputId = "pathsPageLeft", label = NULL, icon = icon("chevron-left"))
                    ),
                    div(
                      style = "display: inline-block;",
                      actionButton(inputId = "pathsPageRight", label = NULL, icon = icon("chevron-right"))
                    )
                  )
                ), br(),
                ####################################################
                ####################################################
                renderUI({
                  draw_examples_grid(input, rv)
                }),
                ####################################################
                ####################################################
                fluidRow(
                  column(
                    width = 2, br(), br(),
                    downloadButton(outputId = "pathsPDF", label = "download PDF",
                                   style = rv$blue_button_style)
                  )
                )
              ),
              tabPanel(
                title = "raw data",
                renderTable(rownames = TRUE, {
                  cluster = rv$selected_cluster
                  
                  centroids = rv$centroids
                  centroid = centroids[rownames(centroids) == cluster,]
                  centroid = t(as.matrix(centroid))
                  prefix = ifelse(cluster %in% rv$modular_clusters, "module", "cluster")
                  rownames(centroid) = paste(prefix, cluster, "centroid")
                  
                  seq = as.numeric(input$selectSequence)
                  phenovectors = rv$sorted_cluster_sequences
                  phenovector = phenovectors[seq,]
                  phenovector = t(as.matrix(phenovector))
                  cimar = rownames(phenovectors)[seq]
                  rownames(phenovector) = paste("sequence", seq, "phenovector (normalized)")
                  
                  
                  table = rbind(centroid, phenovector)
                  
                  if(TRUE)
                  {
                    raw_pvs = rv$rawPhenovectors
                    
                    raw_pv = raw_pvs[rownames(raw_pvs) == cimar,]
                    raw_pv = t(as.matrix(raw_pv))
                    
                    raw_pv = raw_pv[,colnames(raw_pv) %in% colnames(phenovector)]
                    raw_pv = t(as.matrix(raw_pv))
                    rownames(raw_pv) = paste("sequence", seq, "phenovector (raw)")
                    
                    table = rbind(table, raw_pv)
                  }
                  
                  table
                }),
                renderTable(rownames = TRUE, {
                  seq = as.numeric(input$selectSequence)
                  phenovectors = rv$sorted_cluster_sequences
                  phenovector = phenovectors[seq,]
                  phenovector = t(as.matrix(phenovector))
                  cimar = rownames(phenovectors)[seq]

                  raw_pvs = rv$rawPhenovectors
                  
                  raw_pv = raw_pvs[rownames(raw_pvs) == cimar,]
                  raw_pv = t(as.matrix(raw_pv))

                  rownames(raw_pv) = paste("sequence", seq, "phenovector (raw, full)")
                  raw_pv
                }),
                br(), hr(),
                h5("sequence raw data:"), hr(),
                renderDataTable({
                  seq = as.numeric(input$selectSequence)
                  phenovectors = rv$sorted_cluster_sequences
                  cimar = rownames(phenovectors)[seq]

                  seq_coords = rv$sequence_coordinates
                  sequence = seq_coords[rownames(seq_coords) == cimar,]
                  file = sequence$file
                  start = sequence$start
                  stop = sequence$stop
                  
                  raw_dataframes = rv$inputdata
                  if(is.null(raw_dataframes)) return()
                  
                  file_data = raw_dataframes[[file]]
                  seq_data = file_data[start:stop,]
                  seq_data
                })
              )
            ),
            br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),
            br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),
            br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br()
          ),
          tabPanel(
            title = "IGP details",
            br(),
            fluidRow(
              column(
                2,
                renderUI({
                  if(!rv$igp_finished) return()
                  clusters = rownames(isolate(rv$centroids))
                  modular = clusters %in% rv$modular_clusters
                  ch = list()
                  ch[["modular"]] = paste("module", clusters[modular])
                  ch[["non-modular"]] = paste("cluster", clusters[!modular])
                  
                  selectInput(inputId = "viewIGPforCluster", label = NULL, #label = "select cluster", 
                              choices = ch, width = 150, selected = ch[[1]][1])
                })
              ),
              column(
                3,
                #br(),
                renderUI({
                  if(!rv$igp_finished) return()
                  downloadButton(outputId = "igpPDF", label = "download PDF",
                                 style ="background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;")
                })
              )
            ),
            
            renderPlot(width = 700, height = 400, {
              draw_igp_distribution(input, rv)
            }),
            hr(),
            renderUI({
              perm_vector_size = length(rv$all_permutation_results_igp)
              num_clusters = nrow(rv$centroids)
              num_permutations = perm_vector_size / num_clusters
              h5(num_permutations, "total permutations")
            }),
            hr(),
            DT::renderDataTable({
              igpData = rv$igpData
              if(is.null(igpData)) return()
              
              modular_clusters = rv$modular_clusters
              
              modular_rows = rownames(igpData) %in% modular_clusters
              prefix = ifelse(modular_rows, "module", "cluster")
              
              new_rownames = paste(prefix, rownames(igpData), sep = "_")
              rownames(igpData) = new_rownames
              
              colnames(igpData) = c("p-value", "q-value", "IGP score", "cluster size", "permuted clusters used")
              round(igpData, digits = 4)
            })
          ),
          tabPanel(
            title = "q-value",
            renderPlot({
              #qvObject = mdrv$qvObject
              qvObject = rv$qvalue_object
              
              if(!is.null(qvObject)){
                plot(qvObject)
              }
            }),
            renderPlot({
              qvObject = rv$qvalue_object
              if(!is.null(qvObject)){
                hist(qvObject)
              }
            })
          )
        )
      )
    )
  })
}