# EXPERIMENT 5: Logistic Regression in R
# Aim: Classify iris flowers (versicolor vs virginica) using Logistic Regression and check accuracy.

df <- subset(iris, Species != "setosa")
df$Species <- factor(df$Species)
set.seed(123)
i <- sample(nrow(df), 0.7 * nrow(df))
train <- df[i, ]; test <- df[-i, ]
model <- glm(Species ~ ., data = train, family = binomial)
prob <- predict(model, test, type = "response")
pred <- ifelse(prob >= 0.5, "virginica", "versicolor")
cm <- table(Actual = test$Species, Predicted = pred)
print(cm)
cat("Accuracy:", sum(diag(cm)) / sum(cm), "\n")
