inputUI = fluidPage(
  useShinyjs(),
  titlePanel("File Input"),
  uiOutput('input_body')
  # sidebarLayout(
  #   sidebarPanel(
  #     width = 4,
  #     #tags$style(".well { background-color: PaleGreen;}"),
  #     div(
  #       style = "display: inline-block;",
  #       fileInput(inputId = "infiles", label = "choose files", multiple = TRUE, width = 325)
  #     ),
  #     div(
  #       style = "display: inline-block; vertical-align: top; padding-top: 25px;",
  #       actionButton(inputId = "inputinfo", label = NULL, icon = icon("info-circle"))
  #     ),
  #     uiOutput("controls")
  #   ),
  #   mainPanel(
  #     width = 8,
  #     uiOutput("tables")
  #     # tabsetPanel(
  #     #   tabPanel(
  #     #     title = 'big',
  #     #     renderPlot({
  #     #       hist(1000)
  #     #     })
  #     #   )
  #     # )
  #     
  #   )
  # )
)

readfiles = function(input, rv){
  
  datapaths = input$infiles$datapath
  filenames = input$infiles$name
  numfiles = length(datapaths)
  list_of_dataframes = list()
  
  
  
  withProgress(message = "reading files", value = 0, {
    
    common_columns = NULL
    column_factors = list()
    bools = c()
    numerics = c()
    meta = c()
    for(i in 1:numfiles){
      fileDataframe = read.delim(datapaths[i], stringsAsFactors = FALSE)
      unlink(datapaths[i]) #delete the temporary file after the data frame is made
      rownames(fileDataframe) = c(1:nrow(fileDataframe))
      
      #fix misc data for mice
      ph = as.character(fileDataframe$Phase)
      if(!is.null(ph)){
        ph[grep("foraging", ph)] = "Foraging"
        ph[grep("exploration", ph)] = "Exploration"
        fileDataframe$Phase = ph
      }
      
      list_of_dataframes[[i]] = fileDataframe
      
      #find columns that are common to all files
      if(i == 1){
        common_columns = colnames(fileDataframe)
        meta = 1:ncol(fileDataframe)
      }
      #a column is only in common if all previous files have that column
      namesForThisFile = colnames(fileDataframe)
      common_columns = intersect(namesForThisFile, common_columns)
      
      one_factor_columns = c()
      #for each column, find factor info - 
      #factor levels will be stored in the rv list 
      #so that the pv finder doesn't have to compute them for each measure.
      for(col in 1:length(common_columns)){
        levs = levels(as.factor(fileDataframe[[common_columns[col]]]))
        #if there are more than 10 factors, it's probably numeric not categorical 
        if(length(levs) > 10){
          levs = levs[1]
          numerics = unique(c(numerics, col))
        } else{
          #keep track of all factor levels for this column across all files
          column_factors[[common_columns[col]]] = union(column_factors[[common_columns[col]]], levs)
          
          #if there is exactly one factor in this column, it could be meta data.
          if(length(levs) == 1){
            one_factor_columns = c(one_factor_columns, col)
          }
        }
      }
      
      #only columns that have one factor per file for ALL files are meta data
      meta = intersect(one_factor_columns, meta)
      
      incProgress(1/numfiles, detail = paste(i, " / ", numfiles))
    } #end of file loop
    
    #TRY TO INFER THE TYPE OF DATA IN COLUMNS BASED ON THEIR FACTORS
    {
      #select only the columns that all files have
      column_factors = column_factors[names(column_factors) %in% common_columns]
      
      #categorical columns have more than two factors (across all files)
      categorical = unlist(lapply(1:length(column_factors), function(i){
        if(length(column_factors[[i]]) > 2){
          return(names(column_factors[i]))
        }
        return(NULL)
      }))
      #categorical columns are not also meta columns, which have one facter (per) file
      categorical = setdiff(categorical, common_columns[meta])
      
      #logical columns have 2 factors (across all files)
      for(col in 1:length(common_columns)){
        levs = column_factors[[common_columns[col]]]
        if(length(levs) == 2){
          bools = c(bools, col)
        }
      }
      #logical columns are not also meta columns, which have one facter (per) file
      bools = setdiff(bools, meta)
    }
    
  })
  
  #LOOK FOR CERTAIN COLUMNS BASED ON THEIR NAMES
  {
    rectime = grep("time", common_columns, ignore.case = TRUE)
    if(length(rectime) > 1){
      rectime = rectime[1]
    }
    rectime = common_columns[rectime]
    
    xcoor = grep("x", common_columns, ignore.case = TRUE)
    ycoor = grep("y", common_columns, ignore.case = TRUE)
    zcoor = grep("z", common_columns, ignore.case = TRUE)
    if(length(xcoor) > 1){
      xcoor = xcoor[1]
    }
    if(length(ycoor) > 1){
      ycoor = ycoor[1]
    }
    if(length(zcoor) > 1){
      zcoor = zcoor[1]
    }
    xcoor = common_columns[xcoor]
    ycoor = common_columns[ycoor]
    zcoor = common_columns[zcoor]
  }
  
  
  #store in rv so that all stages have access to info about column content
  rv$colnames = common_columns
  rv$columnFactors = column_factors
  
  rv$numeric = common_columns[numerics]
  rv$logical = common_columns[bools]
  rv$categorical = categorical
  rv$meta = common_columns[meta]
  
  rv$recordingTime = rectime
  rv$movement = c(xcoor, ycoor)#, zcoor)
  
  #when new files are loaded, automatically populate the UI with the infered column names
  init_automatic_colnames = list()
  
  init_automatic_colnames$recordingTime = TRUE
  init_automatic_colnames$movement = TRUE
  init_automatic_colnames$logical = TRUE
  init_automatic_colnames$categorical = TRUE
  init_automatic_colnames$meta = TRUE
  init_automatic_colnames$numeric = TRUE
  
  names(list_of_dataframes) = filenames
  rv$inputdata = list_of_dataframes
  rv$init_automatic_colnames = init_automatic_colnames
}

makeDataTablesTab = function(input, rv, selectfilename, fromName, toName, refName, tabname = "files"){
  tabPanel(
    title = tabname,
    div(
      style = "display: inline-block; vertical-align: top;",
      renderUI({
        data = rv$inputdata
        choices = c("select", 1:length(data))
        #names(choices) = c("select", input$infiles$name)
        names(choices) = c("select", names(rv$inputdata))
        
        w = (max(nchar(names(choices)))[1] + 3) * 8
        selectInput(inputId = selectfilename, label = "expand file:", 
                    choices = choices, selected = "select", width = w)
      })
    ),
    div(
      style = "display: inline-block; vertical-align: top;",
      renderUI({
        file = input[[selectfilename]]
        if(length(file) == 0){
          return()
        }
        if(file == "select"){
          return()
        }
        file = as.numeric(file)
        data = rv$inputdata
        max = nrow(data[[file]])
        numericInput(inputId = fromName, label = "from row:", value = 1, min = 1, max = max, width = 100)
      })
    ),
    div(
      style = "display: inline-block; vertical-align: top;",
      renderUI({
        file = input[[selectfilename]]
        if(length(file) == 0){
          return()
        }
        if(file == "select"){
          return()
        }
        file = as.numeric(file)
        data = rv$inputdata
        max = nrow(data[[file]])
        numericInput(inputId = toName, label = "to row:", value = 10, min = 1, max = max, width = 100)
      })
    ),
    div(
      style = "display: inline-block; vertical-align: top; padding-top: 25px;",
      renderUI({
        actionButton(inputId = refName, label = NULL, icon = icon('redo'))
      })
    ),
    renderUI({
      #TODO improve cleanliness
      if(is.null(input$infiles)) return()
      
      plot.list = list()
      data = rv$inputdata
      file = input[[selectfilename]]
      fr = isolate(input[[fromName]])
      t = isolate(input[[toName]])
      #respond to refresh button
      input[[refName]]
      disable(refName)
      
      if(is.null(fr)){
        fromRow = 1
        toRow = 10
      } else {
        fromRow = min(fr, t)
        toRow = max(fr, t)
      }
      
     
      if(length(file) == 0){
        return()
      }
      if(!is.null(data)){
        files = input$infiles
        files$datapath = NULL
        files$size = paste(round(files$size / 1000000, digits = 2), "MB")
        
        if(file == "select"){
          plot.list[[1]] = renderTable({
            files
          })
        } else {
          file = as.numeric(file)
          plot.list[[1]] = renderTable({
            files[1:file,]
          })
          plot.list[[2]] = renderTable(rownames = TRUE, {
            data[[file]][fromRow:toRow,]
          })
          # plot.list[[2]] = DT::renderDataTable({
          #   data[[file]]
          # })
          plot.list[[3]] = renderTable({
            from = file + 1
            if(from > nrow(files)){
              return(NULL)
            }
            to = nrow(files)
            files[from:to,]
          })
        }
        #enable refresh button again after plot is loaded
        enable(refName)
      }
      plot.list
    })
  )
}

selectColUI = function(input, rv, uiControlName, kindOfInfo, label, missing, multiple = TRUE, minCols = 1){
  #get the column names currently selected in the UI
  valuesInUI = input[[uiControlName]]
  
  #this variable is a list, created in readfiles() and updated when the user interacts with the
  #'column interpretation' controls
  init_automatic_colnames = isolate(rv$init_automatic_colnames)
  
  #if 'init' is TRUE (no user input yet) select the column names that are already stored
  #(found automatically by readfiles()) and put them in the UI, the set init to FALSE
  if(init_automatic_colnames[[kindOfInfo]]){
    #if there are NOT values in the UI
    valuesInUI = rv[[kindOfInfo]]
    init_automatic_colnames[[kindOfInfo]] = FALSE
  } else {
    #if 'init' is FALSE, update the stored column names based on the new input
    rv[[kindOfInfo]] = valuesInUI
  }
  
  #if the number of column names selected is less then needed, show a warning
  if(length(rv[[kindOfInfo]]) < minCols & !is.null(missing)){
    label = paste('<font color = "red">', missing, '</font>')
  }
  
  ui = list()
  ui[[1]] = HTML(label)
  ui[[2]] = selectInput(inputId = uiControlName, label = NULL, multiple = multiple,
                        choices = rv$colnames, selected = valuesInUI, width = NULL)
  ui[[3]] = br()
  
  rv$init_automatic_colnames = init_automatic_colnames
  
  return(ui)
  
  
}

info_dialog = function(){
  showModal(
    modalDialog(
      easyClose = TRUE,
      title = "DeepFeats file format",
      HTML(
        "DeepFeats has a standardized data input structure that can be potentially be populated 
        with tracking data acquired from video, wearable devices, GPS, voice patterns, biometrics 
        or other tracking data. The format is a tab delimited text file with the following major columns:
        <ul>
        <li>Recording time – time stamp of behavior tracking and feature recording 
        (video frame, milliseconds, seconds, minutes, date etc)</li>
        
        <li>Module Parsing Factor – logical column indicating the factor(s) for defining discrete behavioral sequences. 
        This could potentially include transitions in and out of a geographical landmark 
        (eg. in home = True/False or 1/0) or changes to behavior, such as a pause in movement (eg. moving = True/False or 1/0).</li>
        
        <li>Movement Tracking – float data columns indicating the position of the tracked body, body parts or wearable device 
        in the X dimension, Y dimension and (optionally) Z dimension.</li>
        
        <li>Movement features – float data describing velocity, distance traveled, gait, number of steps or other features describing movements.</li>
        
        <li>Location features – logical data columns describing the individual’s location in the environment over the course of the behavioral tracking 
        (eg. my home, food source, exposed region, safe region, public space, private space, restaurant, 
        in shelter, outside, airport, another person’s home, at work, in office, etc.)</li>
        
        <li>Internal state features – float data columns describing internal state metrics, 
        such as heart rate, body temperature, galvanic skin response, tremor etc.</li>
        
        <li>Environmental features – float and logical data columns describing environmental features, 
        such as ambient light, altitude, barometric pressure, outside temperature, sunny weather, etc.</li>
        
        <li>Speaking features – float and/or logical data columns describing speech and vocal production state</li>
        
        <li>Activity features – float and/or logical data columns describing activity (eg. eating, jogging, hiking, walking the dog, etc.)</li>
        
        <li>Metadata – string columns detailing metadata of the recorded individual, including age, genotype, identifier, subject number, etc.</li>
        </ul>"
      )
    )
  )
}

draw_arena_3Dscatterplot = function(input, rv){
  
  view_file = 1#as.numeric(input$viewFile3D)
  #view_seq = as.numeric(input$viewSequence3D)
  
  #if(length(view_file) == 0 | length(view_seq) == 0) return()
  
  # sequences = rv$sequence_coordinates
  # rownames(sequences) = NULL
  # file_block = sequences[sequences$file == view_file,]
  # 
  # seq_start = file_block[view_seq,3]
  # seq_end = file_block[view_seq,4]
  # seq_indices = seq_start:seq_end
  
  
  file_dataframe = rv$inputdata[[view_file]]
  
  file_x = file_dataframe[[rv$movement[1]]]
  file_y = file_dataframe[[rv$movement[2]]]
  file_time = file_dataframe[[rv$recordingTime]]
  # NAs = is.na(file_x) | is.na(file_y) | is.na(file_time)
  # file_x = file_x[!NAs]
  # file_y = file_y[!NAs]
  # file_time = file_time[!NAs]
  num_points = max_points = length(file_x)
  
  # if(input$scatterColorType == "main / highlight")
  # {
  #   colors = rep(input$plotColor, max_points)
  #   colors[seq_indices] = input$highlightColor
  # }
  # else if(input$scatterColorType == "gradient")
  # {
  #   if(is.null(input$scatterColorGradient)) return()
  #   
  #   palette = switch (input$scatterColorGradient,
  #                     "rainbow" = rainbow,
  #                     "magma" = magma,
  #                     "viridis" = viridis,
  #                     "heat" = heat.colors,
  #                     "two-color" = {
  #                       if(is.null(input$color1) | is.null(input$color2)) return()
  #                       colorRampPalette(c(input$color1, input$color2))
  #                     }
  #   )
  #   colors = palette(max_points)
  # }
  # else if(input$scatterColorType == "velocity")
  # {
  #   if(is.null(input$slowColor)) return()
  #   
  #   color_range = colorRampPalette(c(input$slowColor, input$fastColor))(40)
  #   
  #   dif_x = diff(file_x)
  #   dif_y = diff(file_y)
  #   speed = sqrt(dif_x^2 + dif_y^2)
  #   
  #   #index into the color palette using the proportion of max speed (half max for aesthetics)
  #   fastest = max(speed) / 2
  #   speed = floor(40 * speed / fastest) + 1 
  #   speed[speed > 40] = 40
  #   colors = color_range[speed]
  # }
  colors = rep('blue', max_points)
  line_width = rep(2, max_points)
  
  #colors[seq_indices] = input$highlightColor
  # if(input$scatterColorType == "main / highlight")
  # {
  #   line_width[seq_indices] = input$scatterLineWidth * 2
  # }
  
  #down sample based on resolution input from the UI
  #resolution = input$rez
  sample_indices = resolution_subsample(max_points, 'high')

  file_x = file_x[sample_indices]
  file_y = file_y[sample_indices]
  file_time = file_time[sample_indices]

  colors = colors[sample_indices]
  line_width = line_width[sample_indices]
  
  
  xlims = c(min(file_x), max(file_x))
  ylims = c(min(file_y), max(file_y))
  zlims = c(0, max(file_time))
  
  theta = 45#input$theta
  phi = 20#input$phi
  
  margins = par()$mar
  margins[4] = 0 #no right margin
  par(mar = margins/2)
  scatter3D(file_x,file_y,file_time, phi = phi, theta = theta, bty = input$scatterBoxType, 
            type = "l", lwd = line_width, colkey = FALSE, col = colors,
            xlim = xlims, ylim = ylims, zlim = zlims,
            ticktype = "detailed", zlab = "time (sec)",
            main = "sample file")
  
  
  max_idnum = isolate(rv$arena_landmark_idnum)
  saved_arena_landmarks = rv$saved_arena_landmarks
  if(length(max_idnum) == 0) return()
  for(idnum in 1:max_idnum)
  {
    ui_block = isolate(rv$arena_landmark_ui_list[[as.character(idnum)]])
    if(is.null(ui_block)) next
    landmark_name_id = paste('arenaLandmarkName', idnum, sep = '')
    landmark_x_id = paste('arenaLandmarkX', idnum, sep = '')
    landmark_y_id = paste('arenaLandmarkY', idnum, sep = '')
    landmark_color_id = paste('arenaLandmarkColor', idnum, sep = '')
    
    colnamex = saved_arena_landmarks[[landmark_x_id]]
    colnamey = saved_arena_landmarks[[landmark_y_id]]
    color = saved_arena_landmarks[[landmark_color_id]]
    x = rep(file_dataframe[[colnamex]][1], 3)
    y = rep(file_dataframe[[colnamey]][1], 3)
    
    z = c(file_time[1], file_time[1]+0.001, file_time[length(file_time)])
    colors = rep(color, 3)
    width = c(10, 3, 3)
    
    scatter3D(x,y,z, type = 'l', add = TRUE, 
              col = colors, lty = 3, colkey = FALSE, lwd = width)
    
    
    
  }
  
}

inputServer = function(input, output, session, rv){
  
  #for some reason, each stage needs it's own version of the save function
  # save_app_data2 = function(rv){
  #   withProgress(message = "saving...",{
  #     
  #     #reset init_automatic_colnames
  #     init_automatic_colnames = isolate(rv$init_automatic_colnames)
  #     for(i in 1:length(init_automatic_colnames))
  #     {
  #       init_automatic_colnames[[i]] = TRUE
  #     }
  #     rv$init_automatic_colnames = init_automatic_colnames
  #     deepFeats_session <<- isolate(reactiveValuesToList(rv))
  #     
  #     print(find("deepFeats_session"))
  #     
  #     for(i in 1:10)
  #     {
  #       Sys.sleep(0.05)
  #       incProgress(1/10)
  #     }
  #   })
  # }
  
  #when files come in, call the function to read them
  observeEvent(input$infiles, {
    readfiles(input, rv)
  })
  
  observeEvent(input$studyName, {
    rv$study_name = input$studyName
    if(is.null(rv$date))
    {
      rv$date = date()
    }
  })
  
  observeEvent(input$inputinfo, {
    info_dialog()
  })
  
  observeEvent(input$saveButton1, {
    disable("saveButton1")
    rv$save_app_data(rv)
    enable("saveButton1")
  })
  
  observeEvent(input$inNext, {
    updateNavbarPage(session, "stages", selected = "Sequence Finder")
  })
  
  
  observeEvent(reactiveValuesToList(input), {
    
    ui_list = isolate(rv$arena_landmark_ui_list)
    if(is.null(ui_list)) return()
    
    saved_arena_landmarks = list()
    
    
    max_idnum = isolate(rv$arena_landmark_idnum)
    if(length(max_idnum) == 0) return()
    
    for(idnum in 1:max_idnum)
    {
      landmark_name_id = paste('arenaLandmarkName', idnum, sep = '')
      landmark_x_id = paste('arenaLandmarkX', idnum, sep = '')
      landmark_y_id = paste('arenaLandmarkY', idnum, sep = '')
      landmark_color_id = paste('arenaLandmarkColor', idnum, sep = '')
      
      remove_button_id = paste('removeArenaLandmark', idnum, sep = '')
      remove_button = input[[remove_button_id]]
      if(is.null(remove_button)) next
      
      #if the remove button was pressed
      if(remove_button > 0)
      {
        #remove the ui block
        rv$arena_landmark_ui_list[[as.character(idnum)]] = NULL
        #remove the saved values
        saved_arena_landmarks[[landmark_name_id]] = NULL
        saved_arena_landmarks[[landmark_x_id]] = NULL
        saved_arena_landmarks[[landmark_y_id]] = NULL
        saved_arena_landmarks[[landmark_color_id]] = NULL
      } 
      else 
      {
        #save the values from the UI into rv
        saved_arena_landmarks[[landmark_name_id]] = input[[landmark_name_id]]
        saved_arena_landmarks[[landmark_x_id]] = input[[landmark_x_id]]
        saved_arena_landmarks[[landmark_y_id]] = input[[landmark_y_id]]
        saved_arena_landmarks[[landmark_color_id]] = input[[landmark_color_id]]
      }
      
    }
    
    rv$saved_arena_landmarks = saved_arena_landmarks
    
  })
  
  
  observeEvent(input$addArenaLandmark, {
    ui_list = isolate(rv$arena_landmark_ui_list)
    if(is.null(ui_list)) ui_list = list()
    
    idnum = isolate(rv$arena_landmark_idnum)
    if(is.null(idnum)) idnum = 1
    rv$arena_landmark_idnum = idnum + 1
    
    landmark_name_id = paste('arenaLandmarkName', idnum, sep = '')
    landmark_x_id = paste('arenaLandmarkX', idnum, sep = '')
    landmark_y_id = paste('arenaLandmarkY', idnum, sep = '')
    landmark_color_id = paste('arenaLandmarkColor', idnum, sep = '')
    
    ui_list[[as.character(idnum)]] = renderUI({
      
      fluidRow(
        column(
          width = 4,
          fluidRow(
            column(
              width = 2,
              actionButton(inputId = paste('removeArenaLandmark', idnum, sep = ''),
                           label = NULL, icon = icon('times'))
            ),
            column(
              width = 10,
              renderUI({
                textboxid = paste('arenaLandmarkName', idnum, sep = '')
                textval = rv$saved_arena_landmarks[[landmark_name_id]]
                print(textval)
                print(landmark_name_id)
                if(is.null(textval)) textval = paste('landmark', idnum)
                
                textInput(inputId = landmark_name_id, label = NULL, width = '100%', value = textval)
                
              })
            )
          )
        ),
        column(
          width = 7,
          fluidRow(
            column(
              width = 4,
              renderUI({
                selectInput(inputId = paste('arenaLandmarkX', idnum, sep = ''), label = NULL,
                            choices = c('select x coord', rv$colnames), width = '100%',
                            selected = rv$saved_arena_landmarks[[landmark_x_id]])
              })
              
            ),
            column(
              width = 4,
              renderUI({
                selectInput(inputId = landmark_y_id, label = NULL,
                            choices = c('select y coord', rv$colnames), width = '100%',
                            selected = rv$saved_arena_landmarks[[landmark_y_id]])
              })
              
            ),
            column(
              width = 4,
              renderUI({
                selected = rv$saved_arena_landmarks[[landmark_color_id]]
                if(is.null(selected)) selected = 'red'
                colourInput(inputId = landmark_color_id, label = NULL, value = selected)
                            
              })
              
            )
          )
        )
      )
      
      
      
      
      # rows = list()
      # rows[[1]] = fluidRow(
      #  
      #     #style = 'padding-right: 0px;',
      #   column(
      #     width = 1, #offset = 0,
      #     actionButton(inputId = paste('removeArenaLandmark', idnum, sep = ''),
      #                  label = NULL, icon = icon('times'))
      #   ),
      #   
      #   column(
      #     width = 3,
      #     renderUI({
      #       textboxid = paste('arenaLandmarkName', idnum, sep = '')
      #       textval = paste('landmark', idnum)
      #       div(
      #         style = 'padding-left: 10px;',
      #         textInput(inputId = textboxid, label = NULL, value = textval, width = '100%')
      #       )
      #     })
      #   ),
      #   column(
      #     width = 3,
      #     selectInput(inputId = paste('arenaLandmarkX', idnum, sep = ''), label = NULL,
      #                 choices = c('select', rv$numeric), width = '100%')
      #   )
      # )
      # 
      # rows[[2]] = fluidRow(
      #   
      #   div(
      #     style = 'display: inline-block; padding-left: 15px;',
      #     selectInput(inputId = paste('arenaLandmarkX', idnum, sep = ''), label = NULL,
      #                 choices = c('select', rv$numeric), width = 150)
      #   ),
      #   div(
      #     style = 'display: inline-block; padding-top:',
      #     selectInput(inputId = paste('arenaLandmarkX', idnum, sep = ''), label = NULL,
      #                 choices = c('select', rv$numeric), width = 150)
      #   )
      #   
      #   # div(
      #   #   style = 'display: inline-block;',
      #   #   colourInput(inputId = 'bigcolor', value = 'red', label = NULL)
      #   # )
      #   #style = 'padding-right: 0px;',
      #   # column(
      #   #   width = 1, #offset = 0,
      #   #   actionButton(inputId = paste('removeArenaLandmark', idnum, sep = ''),
      #   #                label = NULL, icon = icon('times'))
      #   # ),
      #   # 
      #   # column(
      #   #   width = 4,
      #   #   renderUI({
      #   #     textboxid = paste('arenaLandmarkName', idnum, sep = '')
      #   #     textval = paste('landmark', idnum)
      #   #     div(
      #   #       style = 'padding-left: 10px; padding-right: 0px;',
      #   #       textInput(inputId = textboxid, label = NULL, value = textval, width = '100%')
      #   #     )
      #   #   })
      #   # ),
      #   # 
      #   # column(
      #   #   width = 4, offset = 0,
      #   #   renderUI({
      #   #     textboxid = paste('arenaLandmarkName', idnum, sep = '')
      #   #     textval = paste('landmark', idnum)
      #   #     div(
      #   #       style = 'padding-left: 10px;',
      #   #       textInput(inputId = textboxid, label = NULL, value = textval, width = '100%')
      #   #     )
      #   #   })
      #   # )
      # )
      # 
      # 
      # #)
      # return(rows)
    })
    
    rv$arena_landmark_ui_list = ui_list
  })
  
  output$save_controls = renderUI({
    if(is.null(rv$inputdata)) return()
    ui = list()
    
    ui[["name"]] = textInput(inputId = "studyName", label = "study name (optional)", 
                             width = '100%', value = isolate(rv$study_name))
    ui[["bluerow"]] = fluidRow(
      column(
        width = 7,
        actionButton(inputId = "saveButton1", label = "save progress", 
                     style = rv$blue_button_style, icon = icon("save"))
      ),
      column(
        width = 5,
        renderUI({
          if(is.null(rv$inputdata)) return()
          actionButton(inputId = "inNext", label = "next", 
                       style = rv$blue_button_style, icon = icon("step-forward"))
        })
      )
    )
    return(ui)
  })
  
  output$column_controls = renderUI({
    
    if(is.null(rv$inputdata)) return()
    ui = list()
    
    ui[["message"]] = h5("make sure DeepFeats is correctly interpreting columns:")
    ui[["hr"]] = hr()
    ui[["recTime"]] = renderUI({
      selectColUI(input, rv, uiControlName = "recTimeCol", kindOfInfo = "recordingTime",
                  label = "recording time:", missing = "missing recording time", multiple = FALSE)
    })
    ui[["meta"]] = renderUI({
      selectColUI(input, rv, uiControlName = "metaCol", kindOfInfo = "meta",
                  label = "meta data:",
                  missing = "missing meta data (required for organizing behavior sequences)")
    })
    ui[["movement"]] = renderUI({
      selectColUI(input, rv, uiControlName = "moveCol", kindOfInfo = "movement",
                  label = "x and y position tracking:", missing = "requires x and y position tracking", minCols = 2)
    })
    ui[["numeric"]] = renderUI({
      selectColUI(input, rv, uiControlName = "numCol", kindOfInfo = "numeric",
                  label = "columns with numeric data:", missing = NULL)
    })
    ui[["categorical"]] = renderUI({
      selectColUI(input, rv, uiControlName = "catCol", kindOfInfo = "categorical",
                  label = "columns with categorical data:", missing = NULL)
    })
    ui[["logical"]] = renderUI({
      selectColUI(input, rv, uiControlName = "logCol", kindOfInfo = "logical",
                  label = "columns with logical data:", missing = NULL)
    })
    return(ui)
  })
  
  
  # output$tables = renderUI({
  #   if(!is.null(input$infiles)){
  #     tabsetPanel(
  #       makeDataTablesTab(tabname = "files", input, rv, "s0_expandfile", "s0_from", "s0_to", "s0_refresh")
  #     )
  #   } else {
  #     renderPlot({
  #       im = image_read('DeepFeats_Logo.png')
  #       plot(im)
  #     })
  #     #tags$img(src = "DeepFeats_Logo.png", width = 500)
  #   }
  # })
  
  
  output$input_body = renderUI({
    sidebarLayout(
      sidebarPanel(
        width = 4,
        #tags$style(".well { background-color: PaleGreen;}"),
        div(
          style = "display: inline-block;",
          fileInput(inputId = "infiles", label = "choose files", multiple = TRUE, width = 325)
        ),
        div(
          style = "display: inline-block; vertical-align: top; padding-top: 25px;",
          actionButton(inputId = "inputinfo", label = NULL, icon = icon("info-circle"))
        ),
        #uiOutput("controls")
        uiOutput('save_controls'),
        # hr(),
        # renderUI({
        #   rv$arena_landmark_ui_list
        # }),
        # fluidRow(
        #   column(
        #     width = 12,
        #     actionButton(inputId = 'addArenaLandmark', label = 'add arena landmark', icon = icon('plus'))
        #   )
        # ),
        br(),
        uiOutput('column_controls')
      ),
      mainPanel(
        width = 8,
        tabsetPanel(
          tabPanel(
            title = 'deepFeats',
            #uiOutput("tables")
            renderPlot({
              im = image_read('DeepFeats_Logo.png')
              plot(im)
            })
          ),
          tabPanel(
            title = 'arena',
            renderPlot(height = 600, {
              draw_arena_3Dscatterplot(input, rv)
              #hist(rnorm(10000))
            }),
            fluidRow(
              column(
                width = 11,
                renderUI({
                  rv$arena_landmark_ui_list
                })
              )
            ),
            
            fluidRow(
              column(
                width = 12,
                actionButton(inputId = 'addArenaLandmark', label = 'add arena landmark', icon = icon('plus'))
              )
            )
          )
        )
        # uiOutput("tables")
        # tabsetPanel(
        #   tabPanel(
        #     title = 'big',
        #     renderPlot({
        #       hist(1000)
        #     })
        #   )
        # )
        
      )
    )
  })
    
}

