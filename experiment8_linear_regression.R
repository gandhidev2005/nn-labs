# EXPERIMENT 8: Simple Linear Regression in R
# Aim: Predict car stopping distance (dist) from speed using Linear Regression.

model <- lm(dist ~ speed, data = cars)
print(coef(model))
new_s <- data.frame(speed = c(10, 15, 20))
print(predict(model, new_s))
plot(cars$speed, cars$dist, pch = 19, xlab = "Speed", ylab = "Distance")
abline(model, lwd = 2)
