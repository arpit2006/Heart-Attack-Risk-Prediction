## Hyperparameter Tuning using GridSearchCV

To improve the performance of the Random Forest model, **GridSearchCV** was used with **5-fold Cross-Validation**. The following hyperparameters were tuned:

- **n_estimators:** [100, 200, 300]
- **max_depth:** [5, 10, 15]
- **min_samples_split:** [2, 5, 10]

### Best Hyperparameters

- **n_estimators = 300**
  - Using 300 decision trees produced the best performance. More trees generally improve model stability but increase training time.

- **max_depth = 15**
  - A maximum depth of 15 allowed the trees to learn complex patterns while preventing excessive overfitting.

- **min_samples_split = 5**
  - A node must contain at least 5 samples before it can be split. This reduces overfitting compared to the default value of 2.

### Cross-Validation Result

- **Mean Cross-Validation Accuracy = 77.75%**

This score represents the average accuracy across five different train-validation splits. The result indicates that the model is **stable and generalizes consistently** to unseen data.

### Conclusion

The tuned Random Forest achieved a **mean cross-validation accuracy of 77.75%**. Since this performance is very close to the initial model, it suggests that the manually selected hyperparameters were already near optimal. The tuning process confirmed that the chosen Random Forest configuration is reliable and suitable for this heart attack risk prediction task.