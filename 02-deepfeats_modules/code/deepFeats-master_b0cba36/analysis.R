analysis_ui = fluidPage(
  titlePanel("Expression Analysis"),
  uiOutput("analysis_body")
)

#symmetric set difference
symdiff <- function( x, y) { setdiff( union(x, y), intersect(x, y))}

#interprets the input from the 'filter by:' control
#groups the filter factors based on which column in the data they are subsetting.
#returns a list where each element is a character vector of factors for one column
interperet_filter_input = function(filter_input){

  filters = list()
  if(length(filter_input) > 0)
  for(f in 1:length(filter_input))
  {
    #find which column of meta data this factor belongs to
    filter = filter_input[f]
    split = unlist(strsplit(filter, split = ":"))
    meta_col = split[1]
    factor = split[2]
    
    filters[[meta_col]] = c(filters[[meta_col]], factor)
  }
  return(filters)
}

#accepts the interpereted input filters
#returns a logical vector that extracts the matching sequences from the sequence data frames
logical_filter_vector = function(filters, rv){
  meta_data = rv$grouped_meta_data
  cluster_data = rv$grouped_cluster_data
  
  #input from the filter selection arrives as a character vector,
  #we have to re-compute which column of meta data each factor belongs to
  #filters = input$selectedMetaFilters
  #if no filters are selected, all sequences are considered
  subset_vector = rep(TRUE, nrow(meta_data))
  
  if(length(filters) > 0)
  {
    #apply the filters by changing the subset_vector.
    #factors within the same meta column (such as "male" and "female") will be combined with logical OR.
    #factors from different columns (such as "male" and "exploration") will be combined with logical AND
    
    #for each column being used for filtering...
    for(col in 1:length(filters))
    {
      column_subset = rep(FALSE, length(subset_vector))
      factors = filters[[col]]
      
      column = names(filters[col])
      #for each selected factor within this column... 
      for(f in 1:length(factors))
      {
        #subset by this factor
        #most subsetting operations will apply to columns in the meta data frame,
        #but some might come from cluster_data
        if(column %in% colnames(meta_data))
        {
          factor_subset = meta_data[,column] == factors[f]
        }
        else if (column %in% colnames(cluster_data))
        {
          factor_subset = cluster_data[,column] == factors[f]
        }
        column_subset = column_subset | factor_subset
      }
      
      subset_vector = subset_vector & column_subset
    }
  }
  return(subset_vector)
}

#applies the filter produced by logical_filter_vector()
#and makes a bar plot of cluster expression frequencies with modules highlighted in red
filtered_expression_barplot = function(input, rv){
  
  cluster_data = rv$grouped_cluster_data
  modular_clusters = rv$modular_clusters
  
  #subset the sequences based on the input from the UI
  clusters = cluster_data[,"cluster"]
  
  filters = interperet_filter_input(input$selectedMetaFilters)
  subset_vector = logical_filter_vector(filters, rv)
  clusters = clusters[subset_vector]
  
  if(length(clusters) == 0)
  {
    return(barplot(0, main = "no sequences match the input criteria"))
  }
  
  cluster_table = table(clusters)
  cluster_table = sort(cluster_table)
  table_modular = names(cluster_table) %in% modular_clusters
  #name the clusters
  prefix = ifelse(table_modular, "mod", "clust")
  names(cluster_table) = paste(prefix, names(cluster_table), sep = "_")
  #color the clusters
  darkred = rgb(166,28,28, maxColorValue = 255)
  lightgray = rgb(.85,.85,.85)
  colors = ifelse(table_modular, darkred, lightgray)
  
  text_size = 1.15 - min(length(cluster_table) / 100, 0.8)
  
  #use the filters to build the plot title
  title = "cluster expression frequency"
  line_count = 0
  if(length(filters) > 0)
  {
    columns  = NULL
    for(col in 1:length(filters))
    {
      factors = paste(filters[[col]], collapse = ", ")
      column = paste(names(filters[col]), factors, sep = ": ")
      columns = c(columns, column)
      line_count = line_count + 1
    }
    columns = paste(columns, collapse = "\n")
    title = paste(title, columns, sep = "\n")
  }
    
  mar = par()$mar
  mar[3] = mar[3] + line_count #increase the top margin if the title has too many lines
  par(mar = mar)
  barplot(cluster_table, col = colors, ylab = "expression count",
          main = title, cex.names = text_size, las = 2)
  
}

meta_comparison_barplot = function(input, rv){
  cluster_data = rv$grouped_cluster_data
  clusters = cluster_data[,"cluster"]
  
  #subset the clusters vector by the selected meta data filters
  filters = interperet_filter_input(input$comparisonMetaFilters)
  meta_subset_vector = logical_filter_vector(filters, rv)

  #then subset by the selected cluster
  selected_clusters = input$selectedClusters
  cluster_subset_vector = clusters %in% selected_clusters
  
  total_subset_vector = meta_subset_vector & cluster_subset_vector
  
  if(length(which(total_subset_vector)) == 0)
  {
    return(barplot(0, main = "no sequences match the input criteria"))
  }
  
  #count expression frequency among factors of the comparison meta data column
  comparison_column = input$selectedForComparison
  #get the factors for this column
  #it might not be in meta data - it could be in cluster data
  #logical_filter_vector() already handles that, it just needs the right input format
  if(comparison_column == "modular")
  {
    column_factors = c(TRUE, FALSE)
  }
  else if(comparison_column == "partition")
  {
    column_factors = c("train", "test")
  }
  else
  {
    column_factors = rv$columnFactors[[comparison_column]]
  }
  factor_counts = rep(NA, length(column_factors))
  for(f in 1:length(column_factors))
  {
    #use logical_filter_vector() to count expression for each factor
    #put the parameter in the right format
    filter = list()
    filter[[comparison_column]] = column_factors[f]
    factor_subset_vector = logical_filter_vector(filter, rv)
    
    factor_subset_vector = factor_subset_vector & total_subset_vector
      
    factor_counts[f] = length(which(factor_subset_vector))
  }
  names(factor_counts) = column_factors
  
  min_colors = 5
  if(length(column_factors) < min_colors)
  {
    colors = viridis(min_colors)
    start = floor(min_colors / 2 - length(column_factors) / 2) + 1
    end = start + length(column_factors)
    colors = colors[start:end]
  }
  else
  {
    colors = viridis(length(column_factors))
  }
  
  #use the filters to build the plot title
  title = paste("cluster", paste(selected_clusters, collapse = ","), "expression frequency")
  line_count = 0
  if(length(filters) > 0)
  {
    columns  = NULL
    for(col in 1:length(filters))
    {
      factors = paste(filters[[col]], collapse = ", ")
      column = paste(names(filters[col]), factors, sep = ": ")
      columns = c(columns, column)
      line_count = line_count + 1
    }
    columns = paste(columns, collapse = "\n")
    title = paste(title, columns, sep = "\n")
  }
  
  #to control the width of each bar:
  #"space: the amount of space (as a fraction of the average bar width) left before each bar"
  #more work is needed in order to have constant width bars no matter how many
  # if(length(column_factors) < 10)
  # {
  #   stddv = sd(c)
  #   #s = seq(from = min(c) - stddv, to = max(c) + stddv, length.out = 10)
  #   mult = floor(10 / length(c))
  #   
  #   na = rep(NA, mult * length(c))
  #   s = floor(seq(from = 1, to = length(na), length.out = length(c)))
  #   na[s] = c
  #   barplot(na)
  #   
  #   len = length(factor_counts)
  #   multiple = floor(10 / len)
  #   barplot_counts = rep(NA, multiple * len + 4) #pad with 2 empty bars on each side to make it look nicer
  #   indices = seq(from = 3, to = length(barplot_counts) - 2, length.out = len)
  # }
  text_size = 1.15 - min(length(factor_counts) / 70, 0.8)
  
  barplot(factor_counts, main = title, col = colors, ylab = "expression count",
          cex.names = text_size)
}

#organizes the meta data factors into a list that selectInput() can display as filter choices in the UI.
#includes all meta data columns and their factors as well as "modular"(TRUE, FALSE) and "partition"("train", "test")
meta_factor_choices = function(rv){
  meta_columns = rv$meta
  #the user can choose factors from the meta data (male, female, exploration, ThB9/+, etc).
  #they can also choose some factors from other data frames (modular, partition, etc)
  
  #columnFactors is a list of character vectors. we only care about list elements that contain meta data
  meta_factors = rv$columnFactors[meta_columns]
  #get rid of list elements that only have one factor (such as sex if all the sequences are female) 
  #otherwise the select input will display the list name ("sex") 
  #instead of the factor name ("female") and the choice won't be valid
  choices = list()
  for(i in 1:length(meta_factors))
  {
    meta_name = names(meta_factors[i])
    if(length(meta_factors[[i]]) > 1)
    {
      #paste the meta column to in the actual choice,
      #otherwise the input could be ambiguous to the server.
      #for instance, there might be "Phase" = "1" and "mouse" = "1", should be "Phase:1" and "mouse:1"
      choices[[meta_name]] = paste(meta_name, meta_factors[[i]], sep = ":")
    }
  }
  choices[["partition"]] = paste("partition", c("train", "test"), sep = ":")
  choices[["modular"]] = paste("modular", c(TRUE, FALSE), sep = ":")
  return(choices)
}

count_transitions1 = function(rv, subset_vector){
  cluster_data = rv$grouped_cluster_data
  temporal_data = rv$grouped_temporal_data
  meta_data = rv$grouped_meta_data
  modular_clusters = rv$modular_clusters
  
  clusters = as.numeric(cluster_data$cluster)
  orders = as.numeric(temporal_data$order)
  modular = as.logical(cluster_data$modular)
  
  #cluster_names = unique(clusters)
  
  #subset the sequences based on the input from the UI
  clusters = clusters[subset_vector]
  orders = orders[subset_vector]
  modular = modular[subset_vector]
  meta_data = meta_data[subset_vector,]
  
  #paste meta data columns into a single id vector for sorting
  ids = apply(meta_data, 1, paste, collapse = "_")
  #group files/phases together, and sorrt within files based on expression order
  excursion_order = order(ids, orders)
  ordered_clusters = clusters[excursion_order]
  order_index = orders[excursion_order]
  ordered_modular = modular[excursion_order]
  #after subsetting, not all clusters will be represented, and the matrix should shrink.
  #there may be gaps in the rows/cols, such as 1,2,3,7,8,10...
  #so that cluster 1 cannot nessesarily map to row/col 1
  rowscols = sort(unique(clusters))
  map_to_rows = rep(NA, max(rowscols))
  for(i in 1:length(map_to_rows))
  {
    index = which(i == rowscols)
    if(length(index) > 0)
    {
      map_to_rows[i] = index
    }
  }
  
  num_clusters = length(unique(clusters))
  transition_count = matrix(0, nrow = num_clusters, ncol = num_clusters)
  for(exc in 1:(length(ordered_clusters)-1))
  {
    if(order_index[exc] > order_index[exc + 1])
    {
      next #ignore transitions between files
    }
    current_cluster = ordered_clusters[exc]
    next_cluster = ordered_clusters[exc + 1]
    current_cluster_row = map_to_rows[current_cluster]
    next_cluster_col = map_to_rows[next_cluster]
    
    transition_count[current_cluster_row,next_cluster_col] = 
      transition_count[current_cluster_row,next_cluster_col] + 1
  }
  prefix = ifelse(rowscols %in% modular_clusters, "module", "cluster")
  rownames(transition_count) = colnames(transition_count) = paste(prefix, rowscols, sep = "_")
  return(transition_count)
}

count_trans1 = function(cluster_data, coords, nclusters, steps = 1)
{
  #count transitions
  #TODO deal with "0" cluster
  transition_count = matrix(0, nrow = nclusters, ncol = nclusters)
  for(s in 1:(nrow(coords) - steps))
  {
    file = coords[s,]$file
    file_next = coords[s+steps,]$file
    if(file == file_next)
    {
      current_clust = cluster_data[s,]$cluster
      next_clust = cluster_data[s+steps,]$cluster
      transition_count[current_clust, next_clust] = 
        transition_count[current_clust, next_clust] + 1
    }
  }
  rownames(transition_count) = paste("row", 1:nrow(transition_count))
  colnames(transition_count) = paste("col", 1:ncol(transition_count))
  return(transition_count)
}

count_transitions = function(cluster_data, coords, cluster_pos_in_matrix, steps = 1)
{
  nclusters = length(cluster_pos_in_matrix)
  transition_count = matrix(0, nrow = nclusters, ncol = nclusters)
  for(s in 1:(nrow(coords) - steps))
  {
    file = coords[s,]$file
    file_next = coords[s+steps,]$file
    if(file == file_next)
    {
      current_clust = cluster_data[s,]$cluster
      next_clust = cluster_data[s+steps,]$cluster
      
      current_index = cluster_pos_in_matrix[[as.character(current_clust)]]
      next_index = cluster_pos_in_matrix[[as.character(next_clust)]]
      
      transition_count[current_index, next_index] = 
        transition_count[current_index, next_index] + 1
    }
  }
  rownames(transition_count) = colnames(transition_count) = names(cluster_pos_in_matrix)
  return(transition_count)
}

subset_data_and_count_trans = function(filter_input, rv)
{
  #filter_input = input$transitionMeta1
  filters = interperet_filter_input(filter_input)
  filter_indices = logical_filter_vector(filters, rv)
  
  
  cluster_data = rv$grouped_cluster_data[filter_indices,]
  temporal_data = rv$grouped_temporal_data[filter_indices,]
  meta_data = rv$grouped_meta_data[filter_indices,]
  coords = rv$grouped_coords[filter_indices,]
  expr_order = temporal_data$order
  
  
  #reorder by file, break ties with expr order
  reorder = order(coords$file, as.numeric(temporal_data$order))
  cluster_data = cluster_data[reorder,]
  meta_data = meta_data[reorder,]
  coords = coords[reorder,]
  
  
  # #create a list that maps a cluster name (ex '0', '3', '32', ...) 
  # #to it's row / col index in the transition matrix. this deals with the "0" cluster
  clusters = rownames(rv$centroids)
  cluster_pos_in_matrix = as.list(1:length(clusters))
  names(cluster_pos_in_matrix) = clusters
  
  #report clusters that wre not expressed in this subset
  clusters_in_subset = unique(cluster_data$cluster)
  not_expressed = clusters[!(clusters %in% clusters_in_subset)]
  if(length(not_expressed) > 0)
  {
    print("the following clusters were not expressed in this subset of the data:")
    print(not_expressed)
  }
  
  
  trans_counts = count_transitions(cluster_data, coords, cluster_pos_in_matrix)
  return(trans_counts)
}

cluster_transition_probs_plot = function(input, rv){
  
  filters = interperet_filter_input(input$transitionFilters)
  subset_vector = logical_filter_vector(filters, rv)
  
  transition_count = count_transitions(rv, subset_vector)
  
  transition_prob = transition_count / rowSums(transition_count)
  #give the plot a size that will look good with a reasonable range of matrix sizes.
  #a small linear term ensures that large matrices will always grow the plot a little,
  #and a large sqrt term so that tiny matrices are still reasonably sized
  h = w = sqrt(nrow(transition_prob)) * 30 + nrow(transition_prob) * 8 + 25
  ui = list()
  ui[["plot"]] = renderPlot(
    width = w, height = h,
    {
      title = paste("Cluster Transition Probabilities")
      corrplot(transition_prob*100, is.cor = F, main=title, method="square", col = viridis(8),
               tl.cex=0.6, tl.col="black", mar = c(0,0,1,0), cl.lim = c(0, 100))
    }
  )
  ui
}

module_transition_probs_plot = function(input, rv){
  filters = interperet_filter_input(input$transitionFilters)
  subset_vector = logical_filter_vector(filters, rv)
  
  transition_count = count_transitions(rv, subset_vector)
  
  mod_cols = transition_count[,grep("module", colnames(transition_count))]
  nonmod_cols = transition_count[,grep("cluster", colnames(transition_count))]
  mod_col = rowSums(as.matrix(mod_cols))
  nonmod_col = rowSums(as.matrix(nonmod_cols))
  mod_trans_count = cbind("modular" = mod_col, "non-modular" = nonmod_col)
  rownames(mod_trans_count) = rownames(transition_count)

  mod_trans_prob = mod_trans_count / rowSums(mod_trans_count)
  
  #give the plot a size that will look good with a reasonable range of matrix sizes.
  #a small linear term ensures that large matrices will always grow the plot a little,
  #and a large sqrt term so that tiny matrices are still reasonably sized
  h = sqrt(nrow(mod_trans_prob)) * 30 + nrow(mod_trans_prob) * 8 + 25
  w = 400
  ui = list()
  ui[["plot"]] = renderPlot(
    width = w, height = h,
    {
      title = paste("Module Transition Probabilities")
      corrplot(mod_trans_prob*100, is.cor = F, main=title, method="square", col = viridis(8),
               tl.cex=0.6, tl.col="black", mar = c(0,0,3,10), cl.pos = "n")
    }
  )
  ui
}

#contains the expression barplot and the filtering input for it
frequency_tab = function(input, output, session, rv){
  fluidRow(
    column(
      6,
      renderUI({
        choices = meta_factor_choices(rv)
        selectInput(inputId = "selectedMetaFilters", label = "filter by:", choices = choices, multiple = TRUE)
      }),
      renderPlot({
        filtered_expression_barplot(input, rv)
      })
    ),
    column(
      6,
      div(
        style = "display: inline-block; vertical-align: top;",
        renderUI({
          clusters = rownames(rv$centroids)
          modular = clusters %in% rv$modular_clusters
          
          choices = list()
          choices[["modular"]] = clusters[modular]
          choices[["non-modular"]] = clusters[!modular]
          
          selectInput(inputId = "selectedClusters", label = "clusters:", selected = "1",
                      choices = choices, multiple = TRUE, width = 250)
        })
      ),
      div(
        style = "display: inline-block; vertical-align: top;",
        renderUI({
          w = max(nchar(rv$meta)) * 9 + 20
          selectInput(inputId = "selectedForComparison", label = "compare:", choices = rv$meta, width = w)
        })
      ),
      div(
        style = "display: inline-block; vertical-align: top;",
        renderUI({
          choices = meta_factor_choices(rv)
          choices[["modular"]] = NULL
          #react to a match in the comparison and filter selections to reset the choices
          rv$comparison_selection_match
          
          compare = isolate(input$selectedForComparison)
          if(length(compare) != 0)
          {
            choices[[compare]] = NULL #omit the filter choices
          }
          
          selectInput(inputId = "comparisonMetaFilters", label = "filter by:", 
                      choices = choices, multiple = TRUE, width = 250)
        })
      ),
      #actionButton(inputId = "button2", label = "another big button"),
      renderPlot({
        meta_comparison_barplot(input, rv)
      })
    )
  )
}

transitions_tab1 = function(input, output, session, rv){
  fluidRow(
    fluidRow(
      column(
        12,
        column(
          3,
          renderUI({
            #only factors that select entire files at a time are valid subsets for transition matrices
            opts = meta_factor_choices(rv)
            opts = opts[-grep("partition|modular", opts)]
            selectInput(inputId = "transitionMeta1", label = "subset:", multiple = TRUE,
                        choices = opts)
          })
        ),
        column(
          3,
          renderUI({
            #only factors that select entire files at a time are valid subsets for transition matrices
            opts = meta_factor_choices(rv)
            opts = opts[-grep("partition|modular", opts)]
            selectInput(inputId = "transitionMeta2", label = "compare to:", multiple = TRUE,
                        choices = opts)
          })
          
        )
      ),
      fluidRow(
        column(
          width = 12,
          column(
            width = 5,
            renderPlot(height = 550, {

              
              print('--------------------')
              
              filter_input = input$transitionMeta1
              filters = interperet_filter_input(filter_input)
              filter_indices = logical_filter_vector(filters, rv)
              
              
              cluster_data = rv$grouped_cluster_data[filter_indices,]
              temporal_data = rv$grouped_temporal_data[filter_indices,]
              meta_data = rv$grouped_meta_data[filter_indices,]
              coords = rv$grouped_coords[filter_indices,]
              expr_order = temporal_data$order
              
              
              #reorder by file, break ties with expr order
              reorder = order(coords$file, as.numeric(temporal_data$order))
              cluster_data = cluster_data[reorder,]
              meta_data = meta_data[reorder,]
              coords = coords[reorder,]
              
              #create a list that maps a cluster name (ex '0', '3', '32', ...) 
              #to it's row / col index in the transition matrix.
              #this deals with the "0" cluster, as well as clusters that are not expressed in this subset
              clusters_in_subset = unique(cluster_data$cluster)
              nclusters = length(clusters_in_subset)
              cluster_pos_in_matrix = as.list(1:nclusters)
              names(cluster_pos_in_matrix) = clusters_in_subset
              #used like: index = cluster_pos_in_matrix[[as.character(cluster)]]
              
              
              #report clusters that are not expressed in this subset
              all_clusters = rownames(rv$centroids)
              not_expressed = all_clusters[!(all_clusters %in% clusters_in_subset)]
              if(length(not_expressed) > 0)
              {
                print("the following clusters were not expressed in this subset of the data:") 
                print(not_expressed)
              }
              
              
              trans_counts2 = NULL
              
              #if we are comparing two subsets
              filter_input2 = input$transitionMeta2
              if(length(filter_input2) > 0)
              {
                filters2 = interperet_filter_input(filter_input2)
                filter_indices2 = logical_filter_vector(filters2, rv)
                
                cluster_data2 = rv$grouped_cluster_data[filter_indices2,]
                temporal_data2 = rv$grouped_temporal_data[filter_indices2,]
                meta_data2 = rv$grouped_meta_data[filter_indices2,]
                coords2 = rv$grouped_coords[filter_indices2,]
                expr_order2 = temporal_data$order
                
                clusters_in_subset2 = unique(cluster_data2$cluster)
                common_clusters = intersect(clusters_in_subset, clusters_in_subset2)
                mismatches = setdiff(union(clusters_in_subset, clusters_in_subset2), common_clusters)
                
                nclusters = length(common_clusters)
                cluster_pos_in_matrix = as.list(1:nclusters)
                names(cluster_pos_in_matrix) = common_clusters
                
                if(length(mismatches) > 0)
                {
                  print('the following clusters were ommitted because they were not in both subsets')
                  print(mismatches)
                }
                
                trans_counts2 = count_transitions(cluster_data2, coords2, cluster_pos_in_matrix)
                
                #it may be necessary to exclude rows in which no transitions occur.
                #prune clusters until all clusters have transition data
                rowsums = rowSums(trans_counts2)
                bad_clusters = which(rowsums == 0)
                while(length(bad_clusters) > 0)
                {
                  #print('the following clusters were ommited because there was not sufficient data in subset 2:')
                  #print(bad_clusters)
                  
                  trans_counts2 = trans_counts2[-bad_clusters, -bad_clusters]
                  
                  if(length(trans_counts2) < 4)
                  {
                    print('no transition matrix could be built')
                    return()
                  }
                  
                  rowsums = rowSums(trans_counts2)
                  bad_clusters = which(rowsums == 0)
                }
                #report clusters from subset 2 because of bad data
                bad_clusters = setdiff(common_clusters, rownames(trans_counts2))
                if(length(bad_clusters) > 0)
                {
                  print('the following clusters were ommited because there was not sufficient data in subset 2:')
                  print(bad_clusters)
                }
                
                
              }
              #end of second subset work
              
              
              
              
              
              trans_counts = count_transitions(cluster_data, coords, cluster_pos_in_matrix)
              

              #it may be necessary to exclude rows in which no transitions occur.
              #prune clusters until all clusters have transition data
              rowsums = rowSums(trans_counts)
              bad_clusters = which(rowsums == 0)
              while(length(bad_clusters) > 0)
              {
                #print('the following clusters were ommited because there was not sufficient data in subset 1:')
                #print(bad_clusters)
                
                trans_counts = trans_counts[-bad_clusters, -bad_clusters]
                
                
                if(length(trans_counts) < 4)
                {
                  print('no transition matrix could be built')
                  return()
                }
                
                rowsums = rowSums(trans_counts)
                bad_clusters = which(rowsums == 0)
              }
              #report clusters omited from subset 1 because of bad data
              bad_clusters = setdiff(names(cluster_pos_in_matrix), rownames(trans_counts))
              if(length(bad_clusters) > 0)
              {
                print('the following clusters were ommited because there was not sufficient data in subset 1:')
                print(bad_clusters)
              }

              
              
              
              
              #ensure both matrices are correct and have comparable rows / cols
              if(length(filter_input2) > 0)
              {
                #prune clusters from both matrices that had insufficient data in in either matrix
                common_clusters = intersect(rownames(trans_counts), rownames(trans_counts2))
                nclusters = length(common_clusters)
                
                cluster_pos_in_matrix = as.list(1:nclusters)
                names(cluster_pos_in_matrix) = common_clusters
                
                
                #re-count both transition matrices using new rownames to ensure corresponding rows,
                trans_counts = count_transitions(cluster_data, coords, cluster_pos_in_matrix)
                trans_counts2 = count_transitions(cluster_data2, coords2, cluster_pos_in_matrix)
                
                
              }
              
              
              # print('trans1')
              # print(sort(as.numeric(rownames(trans_counts))))
              # print(trans_counts)
              # if(length(filter_input2) > 0)
              # {
              #   print('trans2')
              #   print(sort(as.numeric(rownames(trans_counts2))))
              #   print(trans_counts2)
              # }

              
              #index the list of transition analysis results by the subsets of data
              #list_id = paste(paste(filter_input, collapse = ';'), paste(filter_input2, collapse = ';'), sep = '~')
              list_id = transition_data_listID(input)
              
              all_transition_analysis = rv$all_transition_analysis
              if(is.null(all_transition_analysis)) all_transition_analysis = list()
              
              
              transition_analysis = list()
              transition_analysis[['subset1_transition_counts']] = trans_counts
              transition_analysis[['subset2_transition_counts']] = trans_counts2
              transition_analysis[['messages']] = 'the big message'
              
              all_transition_analysis[[list_id]] = transition_analysis
              rv$all_transition_analysis = all_transition_analysis
              
              
              trans_probs = trans_counts / rowSums(trans_counts)
              
              row_dists = dist(trans_probs)
              row_dendro = as.dendrogram(hclust(row_dists, method = "ward.D2"))
              row_reorder = order.dendrogram(row_dendro)
              trans_probs = trans_probs[row_reorder, row_reorder] #TODO save row reorder for the other plots
              
              #TODO temporary
              rv$row_reorder = row_reorder
              
              #flip the matrix upside down because heatmap draws upside down
              trans_probs = trans_probs[nrow(trans_probs):1,]
              
              subset_str = "all data"
              if(length(filter_input) > 0)
              {
                subset_str = paste(filter_input, collapse = ", ")
              }
              title = paste("transition probabilities for", subset_str)
              heatmap(trans_probs, Rowv = NA, Colv = NA, 
                      scale = "none", main = title, col = viridis(100),
                      labRow = NA, labCol = NA)
            })
          ),
          column(
            width = 5,
            renderPlot(height = 550, {
              
              #filter_input1 = input$transitionMeta1
              filter_input2 = input$transitionMeta2
              #list_id = paste(paste(filter_input1, collapse = ';'), paste(filter_input2, collapse = ';'), sep = '~')
              list_id = transition_data_listID(input)
              
              all_transition_analysis = rv$all_transition_analysis
              transition_analysis = all_transition_analysis[[list_id]]
              trans_counts = transition_analysis[['subset2_transition_counts']]
              
              #trans_counts = rv$trans2
              row_reorder = rv$row_reorder
              if(length(trans_counts) < 4) return()
              
              trans_probs = trans_counts / rowSums(trans_counts)
              
              # row_dists = dist(trans_probs)
              # row_dendro = as.dendrogram(hclust(row_dists, method = "ward.D2"))
              # row_reorder = order.dendrogram(row_dendro)
              trans_probs = trans_probs[row_reorder, row_reorder] #TODO save row reorder for the other plots
              
              
              #flip the matrix upside down because heatmap draws upside down
              trans_probs = trans_probs[nrow(trans_probs):1,]
              
              subset_str = "all data"
              if(length(filter_input2) > 0)
              {
                subset_str = paste(filter_input2, collapse = ", ")
              }
              title = paste("transition probabilities for", subset_str)
              heatmap(trans_probs, Rowv = NA, Colv = NA, 
                      scale = "none", main = title, col = viridis(100),
                      labRow = NA, labCol = NA)
            })
          )
          
        )
      ),
      fluidRow(
        #column(width = 0),
        #nested width 12 columns are here to make the margins prettier
        column(width = 12, column(
          width = 12,
          tabsetPanel(
            id = "transitionsTabset",
            tabPanel(
              title = 'timesteps'
            ),
            tabPanel(
              title = 'significance tests', br(),
              fluidRow(
                column(
                  width = 4,
                  renderUI({
                    # filter_input1 = input$transitionMeta1
                    # filter_input2 = input$transitionMeta2
                    # subset1 = paste(filter_input1, collapse = ';')
                    # subset2 = paste(filter_input2, collapse = ';')
                    # list_id = paste(subset1, subset2, sep = '~')
                    list_id = transition_data_listID(input)
                    
                    all_transition_analysis = rv$all_transition_analysis
                    transition_analysis = all_transition_analysis[[list_id]]
                    trans_counts1 = transition_analysis[['subset1_transition_counts']]
                    trans_counts2 = transition_analysis[['subset2_transition_counts']]
                    
                    ui = list()
                    if(length(trans_counts1) > 4)
                    {
                      fish = fisher.test(trans_counts1, simulate.p.value = TRUE)
                      string = paste("Fisher's exact score for matrix 1: p =", round(fish$p.value, digits = 7))
                      ui[['s1']] = HTML(string)
                    }
                    if(length(trans_counts2) > 4)
                    {
                      fish = fisher.test(trans_counts2, simulate.p.value = TRUE)
                      string = paste("Fisher's exact score for matrix 2: p =", round(fish$p.value, digits = 7))
                      ui[['br']] = br()
                      ui[['s2']] = HTML(string)
                    }
                    ui[['br2']] = br()
                    ui[['br3']] = br()
                      
                    return(ui)
                    
                  })
                )
                
              ),
              fluidRow(
                column(
                  width = 2,
                  numericInput(inputId = "subsetPermNum", label = "number of samples", min = 1, step = 1, value = 100)
                ),
                column(
                  width = 2,
                  div(
                    style = "vertical-align: top; padding-top: 25px;",
                    actionButton(inputId = "stationaryDistPermTest", label = "generate null distribution")
                  )
                )
              ),
              fluidRow(
                column(
                  width = 5,
                  renderPlot({
                    hist(rnorm(10000), breaks = 25)
                  })
                )
              )
            )
          )
        ))
        
        
        
      ),
      fluidRow(
        br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),
        br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br()
      )
      
    )
    
  )
}

transition_data_listID = function(input){
  subset1 = input$transitionMeta1
  subset2 = input$transitionMeta2
  if(length(subset1) == 0) subset1 = "allData"
  if(length(subset2) == 0) subset2 = "allData"
  
  paste(paste(subset1, collapse = ','), paste(subset2, collapse = ','), sep = '~comparedTo~')
}

draw_interactive_heatmap = function(trans_probs, subset_string, mouse_x, mouse_y, input, rv)
{
  nclusters = nrow(trans_probs)
  
  title = "all data"
  if(length(subset_string) > 0)
  {
    title = paste(subset_string, collapse = ", ")
  }
  title = paste("transition probabilities for", title)
  
  leftmar = ceiling(nclusters / 7)
  text_width = nclusters / 75
  #the bigger the plot (in clusters), the smaller the text will be in comparison to a heatmap cell.
  #at about 75 clusters, the text is about the same height as the cells
  
  #c(bottom, left, top, right)
  par(mar = c(1,0,4,1))
  plot(x = NULL, xlim = c(0, nclusters + leftmar), ylim = c(nclusters, 0), 
       main = title, xlab = '', ylab = '', xaxt = 'n', yaxt = 'n', bty = 'n')
  
  n = 100
  #maxval = max(trans_probs, na.rm = TRUE)
  maxval = input$maxHeatmapColor
  color_range = viridis(n)
  color_range = c(color_range, rgb(0.8,0.8,0.8))
  color_range_grayed = gray_out_colors(color_range, integer(0))
  
  mouse_row = NULL
  mouse_col = NULL
  mouse_outside_plot = FALSE
  if(is.null(mouse_y))
  {
    mouse_outside_plot = TRUE
  } 
  else
  {
    mouse_row = floor(mouse_y) + 1
    if(mouse_row <= 0 | mouse_row > nclusters) mouse_outside_plot = TRUE
  }
  if(is.null(mouse_x))
  {
    mouse_outside_plot = TRUE
  }
  else
  {
    mouse_col = floor(mouse_x) - leftmar + 1
    if(mouse_col <= 0 | mouse_col > nclusters) mouse_outside_plot = TRUE
  }
  
  #plot the rows of colors, grayed out if necessary
  for(r in 1:nclusters)
  {
    xright = 1:nclusters + leftmar
    xleft = xright - 1
    ybottom = rep(r, nclusters)
    ytop = ybottom - 1
    
    probs = trans_probs[r,]
    probs = probs / maxval
    indices = ceiling(probs * n)
    indices[indices == 0] = 1
    indices[is.na(indices)] = n + 1 #NAs will be gray
    #colors = color_range[indices]
    if(mouse_outside_plot)
    {
      colors = color_range[indices]
    }
    else if(r == mouse_row)
    {
      colors = color_range[indices]
      clust = rownames(trans_probs)[r]
      prefix = ifelse(clust %in% rv$modular_clusters, "module", "cluster")
      text(x = leftmar / 2, y = r - text_width, labels = paste(prefix, clust))
    } 
    else 
    {
      colors = color_range_grayed[indices]
    }
    
    rect(xleft, ybottom, xright, ytop, col = colors, border = NA)
  }
  
  if(mouse_outside_plot) return()
  
  #otherwise, plot the dotted lines and the text
  if(!is.null(mouse_x))
  {
    x = floor(mouse_x)
    if(x >= leftmar)
    {

      lines(x = rep(x, 2), y = c(0, nclusters), lty = 'dotted')
      lines(x = rep(x + 1, 2), y = c(0, nclusters), lty = 'dotted')
      
      
      clust = rownames(trans_probs)[mouse_col]
      prefix = ifelse(clust %in% rv$modular_clusters, "module", "cluster")
      text(x = x, y = -1.5 * text_width,  labels = paste(prefix, clust))
      
      prob = trans_probs[mouse_row,mouse_col]
      text(x = x, y = mouse_row + 1.25 * text_width, pos = 4, labels = round(prob, digits = 4)) #pos = 4 means 'to the right of'
    }
    
  }
}

draw_transition_heatmap1 = function(input, rv)
{
    print('-------------------')
    subset1 = input$transitionMeta1
    subset2 = input$transitionMeta2
    
    #index the list of transition analysis results by the subsets of data
    #check to see if the analysis for these subsets already exists, otherwise generate it
    list_id = transition_data_listID(input)
    all_transition_analysis = isolate(rv$all_transition_analysis)
    
    transition_analysis = all_transition_analysis[[list_id]]
    trans_counts1 = transition_analysis$subset1_transition_counts
    trans_counts2 = transition_analysis$subset2_transition_counts
    row_reorder = transition_analysis$row_reorder
    trans_probs = NULL
    
    #if there are no results for any subset yet, make sure that 'all_transition_analysis' is a list
    if(is.null(all_transition_analysis)) all_transition_analysis = list()
    
    #if the results do not already exist for these subsets...
    if(is.null(transition_analysis))
    {
      #print('generating new results')
      
      trans_counts1 = subset_data_and_count_trans(filter_input = subset1, rv)
      trans_counts2 = NULL
      if(length(subset2) > 0)
      {
        trans_counts2 = subset_data_and_count_trans(filter_input = subset2, rv)
      }
      
      #normalize rows and deal with NAs if there are rows with no transitions
      rowsums = rowSums(trans_counts1)
      trans_probs = trans_counts1 / rowsums #TODO set bad columns to zero?
      trans_probs[is.na(trans_probs)] = -1 #replace NA's so that clustering works.
      
      #report clusters that had no transitions
      bad_clusters = which(rowsums == 0)
      if(length(bad_clusters) > 0)
      {
        print('the following clusters had no transitions in subset 1:')
        print(names(bad_clusters))
      }
      
      # if(input$countsOrProbs == "counts")
      # {
      #   trans_probs = trans_counts1 #messy solution to making row_reorder based on counts
      # }
      
      row_dists = dist(trans_probs)
      row_dendro = as.dendrogram(hclust(row_dists, method = "ward.D2"))
      row_reorder = order.dendrogram(row_dendro)
      trans_probs = trans_probs[row_reorder, row_reorder]
      
      
      #make sure that NA rows (without transitions) are always at the bottom of the matrix
      na_rows = rowSums(trans_probs) < 0
      trans_probs[na_rows,] = NA #put NAs back so that they aren't colored
      na_reorder = c(which(!na_rows), which(na_rows))
      trans_probs = trans_probs[na_reorder, na_reorder]
      
      
      
      #save the results
      transition_analysis$subset1_transition_counts = trans_counts1
      transition_analysis$subset2_transition_counts = trans_counts2
      transition_analysis$row_reorder = row_reorder[na_reorder]
      transition_analysis$messages = 'the big message'
      
      all_transition_analysis[[list_id]] = transition_analysis
      rv$all_transition_analysis = all_transition_analysis
    }
    else
    {
      #print('using saved results')
      trans_probs = trans_counts1 / rowSums(trans_counts1)
      trans_probs = trans_probs[row_reorder, row_reorder]
    }

    

    mouse = NULL
    prevmouse = isolate(rv$transitionHeatmap1Hover)
    newmouse = input$transitionHeatmap1Hover
    if(is.null(newmouse))
    {
      mouse = prevmouse
    }
    else
    {
      mouse = newmouse
      rv$transitionHeatmap1Hover = mouse
    }
    
    toplot = trans_probs
    if(input$countsOrProbs == "counts")
    {
      toplot = trans_counts1
      toplot[is.na(trans_probs)] = NA
    }
    
    draw_interactive_heatmap(toplot, subset1, mouse$x, mouse$y, input, rv)
    
}

draw_transition_heatmap2 = function(input, rv)
{
  subset1 = input$transitionMeta1
  subset2 = input$transitionMeta2
  #list_id = paste(paste(subset1, collapse = ';'), paste(subset2, collapse = ';'), sep = '~')
  list_id = transition_data_listID(input)
  
  all_transition_analysis = rv$all_transition_analysis
  transition_analysis = all_transition_analysis[[list_id]]
  trans_counts = transition_analysis$subset2_transition_counts
  row_reorder = transition_analysis$row_reorder
  
  if(is.null(trans_counts)) return()
  
  #normalize transition matrix so that the rows are probability distributions.
  rowsums = rowSums(trans_counts)
  trans_probs = trans_counts / rowsums
  #if a cluster had no transitions, that row will have NAs.
  #replace those with a uniform distribution
  #trans_probs[is.na(trans_probs)] = 1 / nrow(trans_probs)
  #trans_probs[is.na(trans_probs)] = -1
  
  
  #report clusters that had no transitions
  bad_clusters = which(rowsums == 0)
  if(length(bad_clusters) > 0)
  {
    print('the following clusters had no transitions in subset 2:')
    print(names(bad_clusters))
  }
  
  
  
  #row_reorder = rv$row_reorder
  #na_reorder = rv$na_reorder
  trans_probs = trans_probs[row_reorder, row_reorder]
  #trans_probs = trans_probs[na_reorder, na_reorder]
  #flip the matrix upside down because heatmap draws upside down
  #trans_probs = trans_probs[nrow(trans_probs):1,]
  
  
  
  mouse = NULL
  prevmouse = isolate(rv$transitionHeatmap2Hover)
  newmouse = input$transitionHeatmap2Hover
  if(is.null(newmouse))
  {
    mouse = prevmouse
  }
  else
  {
    mouse = newmouse
    rv$transitionHeatmap2Hover = mouse
  }
  
  toplot = trans_probs
  if(input$countsOrProbs == "counts")
  {
    toplot = trans_counts
    toplot[is.na(trans_probs)] = NA
  }
  
  draw_interactive_heatmap(toplot, subset2, mouse$x, mouse$y, input, rv)
  
  
  # subset_str = "all data"
  # if(length(subset2) > 0)
  # {
  #   subset_str = paste(subset2, collapse = ", ")
  # }
  # title = paste("transition probabilities for", subset_str)
  # heatmap(trans_probs, Rowv = NA, Colv = NA, 
  #         scale = "none", main = title, col = viridis(100),
  #         labRow = NA, labCol = NA)
}


draw_fingerprint_nulldistr = function(input, rv)
{
  filter_input1 = input$transitionMeta1
  filter_input2 = input$transitionMeta2
  
  if(length(filter_input2) == 0) return()
  
  # subset1 = paste(filter_input1, collapse = ';')
  # subset2 = paste(filter_input2, collapse = ';')
  # list_id = paste(subset1, subset2, sep = '~')
  list_id = transition_data_listID(input)
  
  
  all_transition_analysis = rv$all_transition_analysis
  transition_analysis = all_transition_analysis[[list_id]]
  
  
  nulldistr = transition_analysis$null_distribution
  
  nsamples = length(nulldistr)
  if(nsamples == 0) return()
  
  observed_distance = round(transition_analysis$observed_distance, digits = 4)
  pval = length(which(nulldistr >= observed_distance)) / nsamples
  pval = round(pval, digits = 5)
  
  nbreaks = ceiling(nsamples ^ (9/20))
  
  hst = hist(nulldistr, breaks = nbreaks, plot = FALSE)
  counts = hst$counts
  mids = hst$mids
  ymax = max(counts) * 1.15
  closest_bin = which.min(abs(mids - observed_distance))                    
  cell_height = counts[closest_bin]
  text_ypos = cell_height * 2.3
  text_ypos = min(text_ypos, ymax) #the text doesn't have to be 2x higher than the plot
  text_ypos = max(text_ypos, ymax * 0.7) #cap the pos below
  xmax = max(max(mids, 0.25), observed_distance * 1.15) #red line should be in the window
  xmax = min(xmax, 1) #TVD cannot be above 1. numerical issues can cause this
  ymax = max(ymax, text_ypos * 1.2) #raise the height if the text is high up
  
  
  title = paste("null distribution (", nsamples, " samples)", sep = "")
  lab = "total variation distance between stationary distributions"
  hist(nulldistr, main = title, xlab = lab, breaks = nbreaks,
       xlim = c(0, xmax), ylim = c(0, ymax))
  lines(x = c(observed_distance, observed_distance), y = c(0, text_ypos * 0.8), col = "red", lwd = 4)
  txt = paste("P = ", pval, "\nobserved TVD of ", observed_distance, sep = "")
  text(x = observed_distance, y = text_ypos, labels = txt, col = "red")
}


#DOWNLOAD HANDLERS
#######################################
#######################################
#######################################
transitionHeatmap1_handler = function(input, rv)
{
  downloadHandler(
    filename = function()
    {
      subset = input$transitionMeta1
      if(length(subset) == 0) subset = "allData"
      
      subset = paste(subset, collapse = ",")
      string = paste('transitionsHeatmap_subset', subset, sep = "-")
      make_pdf_filename(string, input)
    },
    content = function(filename)
    {
      pdf(filename)
      draw_transition_heatmap1(input, rv)
      dev.off()
    }
  )
}

transitionHeatmap2_handler = function(input, rv)
{
  downloadHandler(
    filename = function()
    {
      subset = input$transitionMeta2
      if(length(subset) == 0) subset = "allData"
      
      subset = paste(subset, collapse = ",")
      string = paste('transitionsHeatmap_subset', subset, sep = "-")
      make_pdf_filename(string, input)
    },
    content = function(filename)
    {
      pdf(filename)
      draw_transition_heatmap2(input, rv)
      dev.off()
    }
  )
}


fingerprintNullPDF_handler = function(input, rv)
{
  downloadHandler(
    filename = function() 
    {
      subsets = transition_data_listID(input)
      string = paste('stationary_distribution_distance_null', subsets, sep = ":")
      make_pdf_filename(string, input)
      
    },
    content = function(filename)
    {
      pdf(filename, width = 8, height = 5)
      draw_fingerprint_nulldistr(input, rv)
      dev.off()
    }
  )
}

#######################################
#######################################
#######################################



transitions_tab = function(input, output, session, rv){
  fluidRow(
    fluidRow(
      column(
        12,
        column(
          3,
          renderUI({
            #only factors that select entire files at a time are valid subsets for transition matrices
            opts = meta_factor_choices(rv)
            opts = opts[-grep("partition|modular", opts)]
            selectInput(inputId = "transitionMeta1", label = "subset:", multiple = TRUE,
                        choices = opts)
          })
        ),
        column(
          3,
          renderUI({
            #only factors that select entire files at a time are valid subsets for transition matrices
            opts = meta_factor_choices(rv)
            opts = opts[-grep("partition|modular", opts)]
            selectInput(inputId = "transitionMeta2", label = "compare to:", multiple = TRUE,
                        choices = opts)
          })
          
        )
      ),
      fluidRow(
        column(
          width = 12,
          column(
            width = 5,
            plotOutput(outputId = "transitionHeatmap1", height = 550, 
                       hover = hoverOpts('transitionHeatmap1Hover', clip = FALSE, 
                                         nullOutside = FALSE, delay = 40) )
            #plotOutput(outputId = "transitionHeatmap1", height = 550, hoverOpts(id = "transitionHeatmap1Hover"))
          ),
          renderUI({
            
            subset1 = input$transitionMeta1
            subset2 = input$transitionMeta2
            #list_id = paste(paste(subset1, collapse = ';'), paste(subset2, collapse = ';'), sep = '~')
            list_id = transition_data_listID(input)
            
            all_transition_analysis = rv$all_transition_analysis
            transition_analysis = all_transition_analysis[[list_id]]
            trans_counts = transition_analysis[['subset2_transition_counts']]
            
            if(is.null(trans_counts)) return()
            
            
            column(
              width = 5,
              plotOutput(outputId = "transitionHeatmap2", height = 550, 
                         hover = hoverOpts('transitionHeatmap2Hover', clip = FALSE, 
                                           nullOutside = FALSE, delay = 40) )
              # renderPlot(height = 550, {
              #   draw_transition_heatmap2(input, rv)
              # })
            )
          }),
          column(
            width = 2, style = 'padding-right: 25px;',
            fluidRow(
              br(),br(),br(),br(),
              radioButtons(inputId = "countsOrProbs", choiceNames = c("probabilities", "raw counts"),
                           choiceValues = c("probs", "counts"), label = NULL)
            ),
            fluidRow(
              renderUI({
                list_id = transition_data_listID(input)
                transitions = rv$all_transition_analysis[[list_id]]
                transitions = transitions$subset1_transition_counts
                
                cvp = input$countsOrProbs
                if(cvp == "counts")
                {
                  val = max(transitions)
                  maxx = val
                  step = 1
                }
                else if(cvp == "probs")
                {
                  transitions = transitions / rowSums(transitions)
                  val = max(transitions, na.rm = TRUE)
                  maxx = 1
                  step = 0.005                
                }
                
                
                sliderInput(inputId = "maxHeatmapColor", label = "color range", min = 0, max = maxx, step = step, value = val)
              })
            ),
            fluidRow(
              br(),
              downloadButton(outputId = "transitionHeatmapPDF1", label = "download PDF (left)",
                             style = rv$blue_button_style)
            ),
            fluidRow(
              br(),
              renderUI({
                if(length(input$transitionMeta2) == 0) return()
                downloadButton(outputId = "transitionHeatmapPDF2", label = "download PDF (right)",
                               style = rv$blue_button_style)
              })
              
            )
          )
          
        )
      ),
      fluidRow(
        #column(width = 0),
        #nested width 12 columns are here to make the margins prettier
        column(width = 1),
        column(
          width = 11,
          tabsetPanel(
            id = "transitionsTabset",
            tabPanel(title = "spacer"),
            tabPanel(
              title = 'timesteps',
              renderUI({
                ui_rows = list()
                
                #stationary dist cant be shown with raw counts
                if(input$countsOrProbs == "counts") return()
                
                
                subset1 = input$transitionMeta1
                subset2 = input$transitionMeta2
              
                list_id = transition_data_listID(input)
                
                all_transition_analysis = rv$all_transition_analysis
                transition_analysis = all_transition_analysis[[list_id]]
                
                
                
                title1 = "all data"
                if(length(subset1) > 0)
                {
                  title1 = paste(subset1, collapse = ", ")
                }
                title1 = paste("transition probabilities for", title1)
                
                if(length(subset2) > 0)
                {
                  title2 = "all data"
                  if(length(subset2) > 0)
                  {
                    title2 = paste(subset2, collapse = ", ")
                  }
                  title2 = paste("transition probabilities for", title2)
                }
                
               
                n = 100
                color_range = viridis(n)
      
                
                
                row_reorder = transition_analysis$row_reorder
                nclusters = length(row_reorder)
   
                ui_rows[['br1']] = br()
                
                ui_rows[['title1']] = h5(title1)
                
                ui_rows[['sub1']] = fluidRow(
                  column(
                    width = 12,
                    renderPlot(height = 150, {
                      trans_counts1 = transition_analysis[['subset1_transition_counts']]
                      rowsums1 = rowSums(trans_counts1)
                      trans_probs1 = trans_counts1 / rowsums1
                      trans_probs1[rowsums1 == 0,] = 1 / nclusters
                      
                      trans_probs1 = trans_probs1[row_reorder, row_reorder]
                      
                      
                      trans_plot = matrix(0, nrow = nclusters, ncol = nclusters)
                      diag(trans_plot) = 1
                      
                      #maxval = max(trans_probs1)
                      maxval = input$maxHeatmapColor
                      
                      layout_mat = t(matrix(1:10))
                      layout(layout_mat)
                      for(i in 1:10)
                      {
                        
                        trans_plot = trans_plot %*% trans_probs1
                        
                        par(mar = c(0, 0.25, 2.5, 0.25)) #bottom, left, top, right
                        #xlim = c(0, nclusters + leftmar), ylim = c(nclusters, 0)
                        plot(x = NULL, xlim = c(0, nclusters), ylim = c(nclusters, 0), 
                             xaxt = "n", yaxt = "n", xlab = "", ylab = "", bty = "n",
                             main = paste("t =", i))
                        
                        #plot the rows of colors, grayed out if necessary
                        for(r in 1:nclusters)
                        {
                          xright = 1:nclusters
                          xleft = xright - 1
                          ybottom = rep(r, nclusters)
                          ytop = ybottom - 1
                          
                          probs = trans_plot[r,]
                          probs = probs / maxval
                          indices = ceiling(probs * n)
                          indices[indices == 0] = 1
                          indices[is.na(indices)] = n + 1 #NAs will be gray
                          #colors = color_range[indices]
                          
                          colors = color_range[indices]
                          
                          rect(xleft, ybottom, xright, ytop, col = colors, border = NA)
                        }
                      }
                    })
                  )
                  
                )
                
                ui_rows[['sep']] = br()
                if(length(subset2) > 0)
                {
                  ui_rows[['title2']] = h5(title2)
                }
                
                
                ui_rows[['sub2']] = fluidRow(
                  column(
                    width = 12,
                    renderPlot(height = 150, {
                      trans_counts2 = transition_analysis[['subset2_transition_counts']]
                      
                      if(is.null(trans_counts2)) return()
                      
                      rowsums2 = rowSums(trans_counts2)
                      trans_probs2 = trans_counts2 / rowsums2
                      trans_probs2[rowsums2 == 0,] = 1 / nclusters
                      
                      trans_probs2 = trans_probs2[row_reorder, row_reorder]
                      
                      #maxval = max(trans_probs2)
                      maxval = input$maxHeatmapColor
                      
                      trans_plot = matrix(0, nrow = nclusters, ncol = nclusters)
                      diag(trans_plot) = 1
                      
                      layout_mat = t(matrix(1:10))
                      layout(layout_mat)
                      for(t in 1:10)
                      {
                        
                        trans_plot = trans_plot %*% trans_probs2
                        
                        par(mar = c(0, 0.25, 2.5, 0.25)) #bottom, left, top, right
                        #xlim = c(0, nclusters + leftmar), ylim = c(nclusters, 0)
                        plot(x = NULL, xlim = c(0, nclusters), ylim = c(nclusters, 0), 
                             xaxt = "n", yaxt = "n", xlab = "", ylab = "", bty = "n",
                             main = paste("t =", t))
                        
                        #plot the rows of colors, grayed out if necessary
                        for(r in 1:nclusters)
                        {
                          xright = 1:nclusters
                          xleft = xright - 1
                          ybottom = rep(r, nclusters)
                          ytop = ybottom - 1
                          
                          probs = trans_plot[r,]
                          probs = probs / maxval
                          indices = ceiling(probs * n)
                          indices[indices == 0] = 1
                          indices[is.na(indices)] = n + 1 #NAs will be gray
                          #colors = color_range[indices]
                          
                          colors = color_range[indices]
                          
                          rect(xleft, ybottom, xright, ytop, col = colors, border = NA)
                        }
                      }
                      
                    })
                  )
                  
                )
                return(ui_rows)
              })
              
              
              
            ),
            tabPanel(
              title = 'significance tests', br(),
              fluidRow(
                column(
                  width = 2,
                  actionButton(inputId = 'fisherTestButton', label = "run fisher's exact tests", width = '100%'),
                  numericInput(inputId = 'fisherPermNum', label = 'permutations:', value = 1000, width = '100%')
                ),
                column(
                  width = 4,
                  renderUI({
                    
                    #ugly solution to make sure that the fisher test doesn't run
                    #every time all_transition_analysis changes. 
                    #using isolate() around all_transition_analysis isn't enough, 
                    #appearantly because the entire tab reacts to it
                    button = input$fisherTestButton
                    if(length(button) == 0) return()
                    
                    reactor = isolate(rv$fisher_reactor)
                    if(is.null(reactor))
                    {
                      reactor = button
                      rv$fisher_reactor = reactor
                    }
                    if(button > reactor)
                    {
                      rv$fisher_reactor = button
                    } else {
                      return()
                    }
                    
                    
                    
                    disable('fisherTestButton')
                    
                    

                    list_id = transition_data_listID(input)

                    all_transition_analysis = isolate(rv$all_transition_analysis)
                    transition_analysis = all_transition_analysis[[list_id]]
                    trans_counts1 = transition_analysis[['subset1_transition_counts']]
                    trans_counts2 = transition_analysis[['subset2_transition_counts']]
                    #get subset names for the HTML message
                    subset1 = isolate(input$transitionMeta1)
                    subset2 = isolate(input$transitionMeta2)
                    title1 = "all"
                    if(length(subset1) > 0)
                    {
                      title1 = paste(subset1, collapse = ", ")
                    }
                    title1 = paste(title1, 'transitions')
                    
                    if(length(subset2) > 0)
                    {
                      title2 = "all"
                      if(length(subset2) > 0)
                      {
                        title2 = paste(subset2, collapse = ", ")
                      }
                      title2 = paste(title2, 'transitions')
                    }
                    
                    
                    pnum = isolate(input$fisherPermNum)
                    
                    #ui = list()
                    string = "fisher's exact scores:"
                    if(length(trans_counts1) > 4)
                    {
                      fish = fisher.test(trans_counts1, simulate.p.value = TRUE, B = pnum)
                      pval = round(fish$p.value, digits = 7)
                      string = paste(string, '<li>', title1, ': ', pval, '</li>', sep = '')
                      #string = paste("Fisher's exact score for matrix 1: p =", round(fish$p.value, digits = 7))
                      #string = 'the big string'
                      #ui[['s1']] = HTML(string)
                    }
                    if(length(trans_counts2) > 4)
                    {
                      fish = fisher.test(trans_counts2, simulate.p.value = TRUE, B = pnum)
                      pval = round(fish$p.value, digits = 7)
                      string = paste(string, '<li>', title2, ': ', pval, '</li>', sep = '')
                      #string = paste("Fisher's exact score for matrix 2: p =", round(fish$p.value, digits = 7))
                      #string = 'the big string 2'
                      #ui[['br']] = br()
                      #ui[['s2']] = HTML(string)
                    }
                    string = paste('<ul>', string, '</ul')
                    #ui[['br2']] = br()
                    #ui[['br3']] = br()
                    
                    
                    
                    

                    enable('fisherTestButton')
                    
                    return(HTML(string))
                    
                  })
                )
                
              ),
              fluidRow(
                renderUI({
                  if(length(input$transitionMeta2) == 0) return()
                  
                  ui = list()
                  ui[['hr']] = hr()
                  ui[['txt']] = h5('Compare stationary distributions:')
                  
                  ui[['c1']] = column(
                    width = 2,
                    numericInput(inputId = "subsetPermNum", label = "number of samples", min = 1, step = 1, value = 10)
                  )
                  ui[['c2']] = column(
                    width = 2,
                    div(
                      style = "vertical-align: top; padding-top: 25px;",
                      actionButton(inputId = "stationaryDistPermTest", label = "generate null distribution")
                    )
                  )
                  ui[['c3']] = column(
                    width = 2,
                    div(
                      style = "vertical-align: top; padding-top: 25px;",
                      downloadButton(outputId = "fingerprintNullPDF", label = "download PDF",
                                     style = rv$blue_button_style)
                    )
                  )
                  return(ui)
                })
              ),
              fluidRow(
                column(
                  width = 7,
                  renderPlot({
                    
                    draw_fingerprint_nulldistr(input, rv)
                    
                    
                  })
                )
              )
            )
          )
        )

      ),
      fluidRow(
        br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),
        br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br(),br()
      )
      
    )
    
  )
}


start_time_ridge_plots = function(input, rv){

  filters = interperet_filter_input(input$ridgelineFilters)
  subset_vector = logical_filter_vector(filters, rv)
  
  temporal_data = rv$grouped_temporal_data
  cluster_data = rv$grouped_cluster_data
  
  start_times = temporal_data$startTime
  clusters = cluster_data$cluster
  
  start_times = as.numeric(start_times[subset_vector])
  clusters = as.factor(clusters[subset_vector])
  
  timing_frame = data.frame(start = start_times, clust = clusters)
  
  # timing_frame_mod = data.frame(start = as.numeric(as.character(temporalData[selection,]$startRow)),
  #                               mod = as.factor(module_data[selection,]$cluster))
  num_clusters = length(unique(clusters))
  h = sqrt(num_clusters) * 50 + num_clusters * 12 + 25
  
  ui = list()
  ui[["plot"]] = renderPlot(
    height = h,
    {
      ggplot(timing_frame, aes(x = start, y = reorder(clust, -start, FUN = median))) +
        geom_density_ridges(alpha = 0.8, scale = 1, jittered_points = TRUE, position = "raincloud") + 
        theme_ridges() + ggtitle("Cluster Expression Start Times") + ylab("cluster") + xlab("start time (seconds)") +
        theme(plot.title = element_text(hjust = 0.5), axis.title = element_text(hjust = 0.5, vjust = 0.5, face = "bold"))
    }
  )
  
  ui
}

timing_tab = function(input, output, session, rv){
  fluidRow(
    column(
      5,
      selectInput(inputId = "ridgelineFilters", label = "Filter by:", multiple = TRUE, 
                  choices = meta_factor_choices(rv)),
      renderUI({
        start_time_ridge_plots(input, rv)
      })
    )
  )
}

total_variation = function(d1, d2){
  sum(abs(d1 - d2)) / 2
}

range2 = function(x)
{
  diff(range(x))
}

stationary_distance = function(prob1, prob2)
{
  
  e1 = eigen(t(prob1))
  e2 = eigen(t(prob2))
  v1 = e1$vectors[,1]
  v2 = e2$vectors[,1]
  stat1 = Re(v1) / sum(Re(v1))
  stat2 = Re(v2) / sum(Re(v2))
  
  total_var = total_variation(stat1, stat2)
  
  
  if(range2(stat1) > 1.001 | range2(stat2) > 1.001 | 
     abs(sum(stat1) - 1) > 0.001 | abs(sum(stat2) - 1) > 0.001 |
     total_var > 1 | total_var < 0)
  {
    print('something went wrong...numerical issue?')
    print(range(stat1))
    print(range(stat2))
    return(NA)
  }
  
  # wrong = FALSE
  # if(min(stat1) < -0.01 | max(stat1) > 1.01)
  # {
  #   print('stat1 out of range')
  #   wrong = TRUE
  # }
  # if(min(stat2) < -0.01 | max(stat2) > 1.01)
  # {
  #   print('stat2 out of range')
  #   wrong = TRUE
  # }
  # if(abs(sum(stat1) - 1) > 0.01)
  # {
  #   print('stat 1 doesnt sum to 1')
  #   wrong = TRUE
  # }
  # if(abs(sum(stat2) - 1) > 0.01)
  # {
  #   print('stat 2 doesnt sum to 1')
  #   wrong = TRUE
  # }
  # 
  # if(wrong)
  # {
  #   print('something went wrong:')
  #   print('prob1'); print(rowSums(prob1))
  #   print('prob2'); print(rowSums(prob2))
  # }
  total_var
}

generate_stationary_dist_null = function(input, rv){
  
  pnum = input$subsetPermNum
  
  
  cluster_data = rv$grouped_cluster_data
  temporal_data = rv$grouped_temporal_data
  meta_data = rv$grouped_meta_data
  coords = rv$grouped_coords
  expr_order = temporal_data$order
  
  nfiles = length(unique(coords$file))
  
  
  
  filter_input1 = input$transitionMeta1
  filter_input2 = input$transitionMeta2
  #count the size of each subset (number of files)
  filter_indices1 = logical_filter_vector(interperet_filter_input(filter_input1), rv)
  filter_indices2 = logical_filter_vector(interperet_filter_input(filter_input2), rv)
  subset1_nfiles = length(unique(coords[filter_indices1,]$file))
  subset2_nfiles = length(unique(coords[filter_indices2,]$file))
  
  
  #reorder by file, break ties with expr order
  reorder = order(coords$file, as.numeric(temporal_data$order))
  cluster_data = cluster_data[reorder,]
  meta_data = meta_data[reorder,]
  coords = coords[reorder,]
  
  
  
  # subset1 = paste(filter_input1, collapse = ';')
  # subset2 = paste(filter_input2, collapse = ';')
  # list_id = paste(subset1, subset2, sep = '~')
  list_id = transition_data_listID(input)
  
  
  all_transition_analysis = rv$all_transition_analysis
  transition_analysis = all_transition_analysis[[list_id]]
  trans_counts1 = transition_analysis$subset1_transition_counts
  trans_counts2 = transition_analysis$subset2_transition_counts
  prev_nulldistr = transition_analysis$null_distribution
  
  
  all_clusters = rownames(rv$centroids)
  nclusters = length(all_clusters)
  cluster_pos_in_matrix = as.list(1:nclusters)
  names(cluster_pos_in_matrix) = all_clusters   
  
  
  #normalize each row so that it is a distribution.
  #if a row sums to 0 it can't be noramlized, it should be set to uniform
  trans_prob1 = trans_counts1 / rowSums(trans_counts1)
  trans_prob2 = trans_counts2 / rowSums(trans_counts2)
  trans_prob1[is.na(trans_prob1)] = 1 / nclusters
  trans_prob2[is.na(trans_prob2)] = 1 / nclusters
  
  
  
  
  observed_dist = stationary_distance(trans_prob1, trans_prob2)
  
  transition_analysis$observed_distance = observed_dist
  
  new_nulldistr = rep(NA, pnum)
  withProgress(message = "Comparing subsets:", value = 0, {
    for(i in 1:pnum)
    {
      files1 = sample(nfiles, size = subset1_nfiles)
      files2 = sample((1:nfiles)[-files1], size = subset2_nfiles)
      partition1 = coords$file %in% files1
      partition2 = coords$file %in% files2
      trans1 = count_transitions(cluster_data[partition1,], coords[partition1,], cluster_pos_in_matrix)
      trans2 = count_transitions(cluster_data[partition2,], coords[partition2,], cluster_pos_in_matrix)
      
      prob1 = trans1 / rowSums(trans1)
      prob2 = trans2 / rowSums(trans2)
      prob1[is.na(prob1)] = 1 / nclusters
      prob2[is.na(prob2)] = 1 / nclusters
      
      
      
      total_var = stationary_distance(prob1, prob2)
      new_nulldistr[i] = total_var
      
      incProgress(amount = 1/pnum, detail = paste(i, "/", pnum))
    }
  })
  new_nulldistr = new_nulldistr[!is.na(new_nulldistr)]
  
  
  nulldistr = c(prev_nulldistr, new_nulldistr)
  transition_analysis$null_distribution = nulldistr
  all_transition_analysis[[list_id]] = transition_analysis
  
  rv$all_transition_analysis = all_transition_analysis
  
}


analysis_server = function(input, output, session, rv)
{
  #the following code and the reactive variable are here to ensure valid inputs.
  #if the user choses to compare "Mouse", they can't also filter by "Mouse:42" for example.
  #the counter causes the input UI to react and clear the filter selection if they match
  rv$comparison_selection_match = 0
  observeEvent(input$selectedForComparison,{
    comparison_meta_filters = input$comparisonMetaFilters
    if(length(comparison_meta_filters) == 0) return()
    
    meta = unlist(strsplit(comparison_meta_filters, split = ":"))
    column_indices = seq(from = 1, by = 2, length.out = length(comparison_meta_filters))
    selected_columns = unique(meta[column_indices])
    #if the new choice for comparison is one of the meta columns being filtered,
    #the filter choices have to be updated. the counter below will cause the filter input to react, 
    #and remove the comparison choice from the filter choices
    counter = isolate(rv$comparison_selection_match)
    if(input$selectedForComparison %in% selected_columns)
    {
      rv$comparison_selection_match = counter + 1
    }
    #otherwise if the comparison choice was previously one of the filter choices, 
    #reset the options again to include what was previously omitted
    else if (counter == 1)
    {
      rv$comparison_selection_match = 0
    }
  })
  
  
  
  observeEvent(input$stationaryDistPermTest, {
    disable("stationaryDistPermTest")
    generate_stationary_dist_null(input, rv)
    enable("stationaryDistPermTest")
  })
  
  # observeEvent(input$fisherTestButton, {
  #   reactor = rv$fisher_test_reactor
  #   if(is.null(reactor)) reactor = 0
  #   reactor = reactor + 1
  #   rv$fisher_test_reactor = reactor
  #   
  # })
  # 
  # 
  # 
  # output$displayFisherScores = renderUI({
  #   #print('reacting to fisher')
  #   reactor = rv$fisher_test_reactor
  #   if(length(reactor) == 0) return()
  #   if(reactor == 0) return()
  #   
  #   list_id = transition_data_listID(input)
  #   
  #   all_transition_analysis = isolate(rv$all_transition_analysis)
  #   transition_analysis = all_transition_analysis[[list_id]]
  #   trans_counts1 = transition_analysis[['subset1_transition_counts']]
  #   trans_counts2 = transition_analysis[['subset2_transition_counts']]
  #   
  #   print('running fisher')
  #   #ui = list()
  #   fish1 = fish2 = NULL
  #   if(length(trans_counts1) > 4) #at least 2x2 matrix
  #   {
  #     fish1 = fisher.test(trans_counts1, simulate.p.value = TRUE)
  #     rv$subset1_fisher_score = fish1$p.value
  #     #string = paste("Fisher's exact score for matrix 1: p =", round(fish$p.value, digits = 7))
  #     #string = 'the big string'
  #     #ui[['s1']] = HTML(string)
  #   }
  #   if(length(trans_counts2) > 4)
  #   {
  #     fish2 = fisher.test(trans_counts2, simulate.p.value = TRUE)
  #     rv$subset2_fisher_score = fish2$p.value
  #     #string = paste("Fisher's exact score for matrix 2: p =", round(fish$p.value, digits = 7))
  #     #string = 'the big string 2'
  #     #ui[['br']] = br()
  #     #ui[['s2']] = HTML(string)
  #   }
  #   
  #   #ui[['br2']] = br()
  #   #ui[['br3']] = br()
  #   
  #   #return(ui)
  #   #fish1 = rv$subset1_fisher_score
  #   #fish2 = rv$subset2_fisher_score
  #   
  #   HTML(paste('the big text', fish1, fish2))
  # })
  
  #DOWNLOADING STUFF
  ############################################
  ############################################
  output$transitionHeatmapPDF1 = transitionHeatmap1_handler(input, rv)
  output$transitionHeatmapPDF2 = transitionHeatmap2_handler(input, rv)
  output$fingerprintNullPDF = fingerprintNullPDF_handler(input, rv)
  ############################################
  
  #INTERACTIVE PLOTS
  ############################################
  ############################################
  output$transitionHeatmap1 = renderPlot(height = 550, { 
    draw_transition_heatmap1(input, rv)
  })
  output$transitionHeatmap2 = renderPlot(height = 550, {
    draw_transition_heatmap2(input, rv)
  })
  ############################################
  ############################################
  
  output$analysis_body = renderUI({
    if(!rv$modules_found) return()
    ####################################
    
    ####################################
    tabsetPanel(
      tabPanel(
        title = "frequency",
        br(),
        frequency_tab(input, output, session, rv)
      ),
      tabPanel(
        title = "transitions",
        br(),
        transitions_tab(input, output, session, rv)
      ),
      tabPanel(
        title = "timing",
        br(),
        timing_tab(input, output, session, rv)
      )
    )
  })
}