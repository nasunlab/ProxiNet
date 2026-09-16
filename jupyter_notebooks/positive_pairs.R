# setwd('./for_distance_calculation/')


library(proxy)
options(scipen=999)
options(digits = 15)

splitWithOverlap <- function(vec, seg.length, overlap) {
  starts = seq(1, length(vec), by=seg.length-overlap)
  ends   = starts + seg.length - 1
  ends[ends > length(vec)] = length(vec)

  lapply(1:length(starts), function(i) vec[starts[i]:ends[i]])
}

############
folders=list.dirs('./metadata')
folders
folders=folders[c(24,29,34,39)]
# folders=folders[c(39)]
folders

for (f in folders){
  fid=strsplit(f,'/')[[1]][10]
  print(fid)
  df=read.csv(paste(f,'cell_metadata_with_cluster_annotation.csv',sep='/'),header = T,numerals = 'no.loss')
  dim(df)
  head(df)
  #df$cell_label=as.character(df$cell_label)
  
  ### 
  tb=table(df$brain_section_label)
  print(length(tb))

  for (t in names(tb)){
    print(t)
    newdf=c()
    data=df[df$brain_section_label==t,]
    dim(data)
    rownames(data)=data$cell_label
    data$x=as.numeric(data$x)
    data$y=as.numeric(data$y)
    
    dfsel=data[,c('x','y')]*1000
    rownames(dfsel)=data$cell_label

    mylist=splitWithOverlap(1:nrow(dfsel), 2000, 100)

    myres=c()
    for (list in mylist){
      ids=list
      if (length(ids)>100){
        dfseltmp=dfsel[ids,]
        dd=dist(dfseltmp, dfseltmp, method="euclidean")
        newdf=c()
        for (i in c(1:(nrow(dd)-1))){
          for (j in c((i+1):ncol(dd))){
            val=dd[i,j]
            if (val <= 20){
            newdf=rbind(newdf,c(rownames(dd)[i],colnames(dd)[j],val))
            }
          }
        }
        newdf=as.data.frame(newdf)
        if (nrow(newdf)>0){
          colnames(newdf)=c('cell1','cell2','dist')
          newdf$cell1.type=data[newdf$cell1,'subclass']
          newdf$cell2.type=data[newdf$cell2,'subclass']
          newdfsel=newdf[newdf$cell1.type!=newdf$cell2.type,]
          # myres=rbind(myres,newdfsel)
          myres=rbind(myres,newdf)
        }
      }
    }

    myres$ids=paste(myres$cell1,myres$cell2,sep='.')
    myids=unique(myres$ids)
    newdf=c()
    for (i in myids){
      tmp=myres[myres$ids==i,]
      newdf=rbind(newdf,tmp[1,])
    }
    dim(myres)
    dim(newdf)

    # dd=dist(dfselnew, dfselnew, method="euclidean")
    
    # ## distance < 20um 
    # for (i in c(1:(nrow(dd)-1))){
    #   for (j in c((i+1):ncol(dd))){
    #     val=dd[i,j]
    #     if (val <= 20){
    #       newdf=rbind(newdf,c(rownames(dd)[i],colnames(dd)[j],val))
    #     }
    #   }
    # }
    # newdf=as.data.frame(newdf)
    # colnames(newdf)=c('cell1','cell2','dist')


    write.table(newdf,file=paste(t,'.distall_cellpairs20.txt',sep=''),sep='\t',quote = F,row.names = F)
  }
}

###
