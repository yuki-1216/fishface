#Data standardisation---------------------

#1. Set up ---------------------------
#set working directory
setwd("~/Data Analysis")
#import raw data
raw.data <- read.csv("cleaned_Gt_data.csv", header = TRUE)
#load required packages
library(tidyverse)
library(dplyr)

#2. Data cleaning -------------------------------
#remove unused columns
data <- select(raw.data, -fish_id, -species, -gonad_stage, 
                      -caab_common, -scientific_name)
#filter out all unknown sex data
data <- data %>% filter(!(sex=="Unknown"))
#assign sex as factor
data$sex <- factor(data$sex)

#PCA----------
#load required packages
library(ggplot2)
library(reshape2)

#select only traits for PCA
morpho <- select(data, -sex)

# Run PCA
pca <- prcomp(morpho, scale. = TRUE)

# Compute variance explained
variance <- pca$sdev^2 / sum(pca$sdev^2)

# Scree plot
qplot(1:length(variance), variance) +
  geom_line() +
  geom_point(size = 2) +
    xlab("Principal Component") +
  ylab("Variance Explained") +
  ggtitle("Scree Plot") +
  ylim(0, 1)

#plot PCA biplot
scores <- as.data.frame(pca$x)
scores$sex <- data$sex
loadings <- as.data.frame(pca$rotation[,2:3])
loadings$trait <- rownames(loadings)
# variance explained
var_exp <- summary(pca)$importance[2,2:3] * 100
# scale factor to stretch loadings into score space
scale_factor <- 5
ggplot() +
  # individuals
  geom_point(data = scores,
             aes(x = PC2, y = PC3, colour = sex),
             alpha = 0.7, size = 3) +
  
  # loading arrows
  geom_segment(data = loadings,
               aes(x = 0, y = 0,
                   xend = PC2 * scale_factor,
                   yend = PC3 * scale_factor),
               arrow = arrow(length = unit(0.25, "cm")),
               colour = "purple", linewidth = 0.8) +
  
  # loading labels
  geom_text(data = loadings,
            aes(x = PC2 * scale_factor,
                y = PC3 * scale_factor,
                label = trait),
            colour = "red", size = 4, vjust = -0.5) +
  
  # dual axes: scores (primary) + loadings (secondary)
  scale_x_continuous(
    name = paste0("PC2 (", round(var_exp[1], 2), "%)"),
    sec.axis = sec_axis(~ . / scale_factor,
                        name = "PC2 loadings")) +
  scale_y_continuous(
    name = paste0("PC3 (", round(var_exp[2], 2), "%)"),
    sec.axis = sec_axis(~ . / scale_factor,
                        name = "PC3 loadings")) +
  theme_minimal(base_size = 14) +
  labs(title = "PCA Biplot")

#Model predictions ------------------------------
##set training and testing data
set.seed(1)
trainIndex <- sample(1:nrow(data), 0.7 * nrow(data))
train.data <- data[trainIndex, ]
test.data <- data[-trainIndex, ]

#A. Logistic Regression--------------
#load required packages
library(visreg)
library(caret)

#setup
logr_train<- train.data
logr_train$sex <- ifelse(train.data$sex == "Female", 1, 0) #Male=0, Female=1
logr_test <- test.data
logr_test$sex <- ifelse(test.data$sex == "Female", 1, 0) #Male=0, Female=1

#Fit in the model with the training data
model_log <- glm(sex ~ FL +., family=binomial (link='logit'), data=logr_train)
summary(model_log)

#Predict
fitted.results <- predict(model_log, newdata=logr_test, type='response')
fitted.results <- ifelse(fitted.results > 0.5,1,0)
# Convert predictions to factor with correct levels
predictions <- factor(fitted.results, levels = c(0,1))
# Ensure test labels are also factors with same levels
test.labels <- factor(logr_test$sex, levels = c(0,1))
# Confusion matrix
confusionMatrix(predictions, test.labels, positive = "1")

#B. LASSO----------
#load required packages
library(glmnet)

##setup
las_train<- train.data
las_train$sex <- ifelse(train.data$sex == "Female", 1, 0) #Male=0, Female=1
las_test <- test.data
las_test$sex <- ifelse(test.data$sex == "Female", 1, 0) #Male=0, Female=1

# predictors
morpho_las <- las_train %>% select(-sex)
x <- data.matrix(morpho_las)
# response
y <- las_train$sex
#run LASSO
set.seed(123)
cv_model <- cv.glmnet(x, y, alpha = 1, family = "binomial")
best_lambda <- cv_model$lambda.min
best_model <- glmnet(x, y, alpha = 1, lambda = best_lambda, family = "binomial")
coef(best_model)

# Predict
morpho_test <- test.data %>% select(-sex)
x_test <- data.matrix(morpho_test)
y_test <- ifelse(test.data$sex == "Female", 1, 0)

#Predicition accuracy
pred_prob <- predict(best_model, newx = x_test, 
                     s = best_lambda, type = "response")
pred_class <- ifelse(pred_prob > 0.5, 1, 0)

confusionMatrix(
  factor(pred_class),
  factor(y_test),
  positive = "1"
) #1 = Female

#C. Classification Tree-------------------------
#load required packages
library(rpart)
library(rpart.plot)

#run classification tree model
set.seed(123) # For reproducibility
tree_model <- rpart(
  sex ~ .,          # Formula: target ~ predictors
  data = train.data,          # Dataset
  method = "class",     # Classification mode
  control = rpart.control(cp = 0.01) # Complexity parameter to avoid overfitting
)

# Print model summary
print(tree_model)

# Plot the tree
rpart.plot(tree_model, type = 2, extra = 104, fallen.leaves = TRUE,
           main = "Classification Tree")

# Predict on the test dataset
tree_predictions <- predict(tree_model, test.data, type = "class")
# Confusion Matrix
confusionMatrix(tree_predictions, test.data$sex)

#D. Random Forest---------------------
#load required packages
library(randomForest)

rf_model <- randomForest(sex ~ ., data = train.data)
#Print the summary of the forest
print(rf_model)
#Note the significance of each features in the forest
importance(rf_model)

#Predict
rf_predictions <- predict(rf_model, test.data)
confusionMatrix(rf_predictions, test.data$sex)
