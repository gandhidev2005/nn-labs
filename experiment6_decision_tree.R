# EXPERIMENT 6: Decision Tree in R
# Aim: Build and plot a Decision Tree on the iris dataset and find its accuracy.
# Run once if these packages are not already installed.
if (!requireNamespace("rpart", quietly = TRUE) || !requireNamespace("rpart.plot", quietly = TRUE)) {
  install.packages(c("rpart", "rpart.plot"))
}

library(rpart)
library(rpart.plot)
set.seed(123)
i <- sample(nrow(iris), 0.7 * nrow(iris))
train <- iris[i, ]; test <- iris[-i, ]
model <- rpart(Species ~ ., data = train, method = "class")
rpart.plot(model)
pred <- predict(model, test, type = "class")
cm <- table(Actual = test$Species, Predicted = pred)
print(cm)
cat("Accuracy:", sum(diag(cm)) / sum(cm), "\n")
