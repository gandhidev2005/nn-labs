# EXPERIMENT 7: K-Means Clustering in R
# Aim: Group iris petal data into 3 clusters using K-Means and plot the clusters.

x <- iris[, 3:4]
set.seed(123)
km <- kmeans(x, centers = 3, nstart = 20)
print(km$size)
print(table(iris$Species, km$cluster))
plot(x, col = km$cluster, pch = 19, main = "K-Means Clusters")
points(km$centers, col = 1:3, pch = 8, cex = 2)
