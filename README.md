# Enhancing-Electric-Vehicle-Charging-Efficiency-and-Ensuring-Reliable-SystemThrough-Machine-Learning-
% Simulated Dataset for EV Charging Sessions
num_samples = 1000; % Number of records
Starting_SOC = randi([10, 90], num_samples, 1);  % SOC range 10-90%
Time_of_Charge = randi([0, 23], num_samples, 1); % Hour of the day (0-23)
Day_of_Week = randi([1, 7], num_samples, 1);     % Day of the week (1-7)
Duration_Class = randi([1, 3], num_samples, 1);  % Classes: 1: <2 hrs, 2: 2-6 hrs, 3: >6 hrs

% Combine features into a dataset
data = [Starting_SOC, Time_of_Charge, Day_of_Week];
labels = Duration_Class;

% Split Dataset into Training and Testing Sets
cv = cvpartition(num_samples, 'HoldOut', 0.2);
trainIdx = training(cv);
testIdx = test(cv);

X_train = data(trainIdx, :);
y_train = labels(trainIdx);
X_test = data(testIdx, :);
y_test = labels(testIdx);

% Train Random Forest Classifier with OOB Predictor Importance
numTrees = 100; % Number of trees in the forest
RandomForestModel = TreeBagger(numTrees, X_train, y_train, ...
    'OOBPrediction', 'On', 'OOBPredictorImportance', 'On', 'Method', 'classification');

% Test the Model
[predictions, scores] = predict(RandomForestModel, X_test);
predictions = str2double(predictions); % Convert predictions to numeric

% Evaluate Accuracy
accuracy = sum(predictions == y_test) / length(y_test) * 100;
disp(['Classification Accuracy: ', num2str(accuracy), '%']);

% ---------------- Additional Graphs ----------------

% 1. Feature Distribution Histograms
figure;
subplot(3, 1, 1);
histogram(Starting_SOC, 15, 'FaceColor', 'b');
xlabel('Starting SOC');
ylabel('Frequency');
title('Distribution of Starting SOC');

subplot(3, 1, 2);
histogram(Time_of_Charge, 24, 'FaceColor', 'r');
xlabel('Time of Charge (Hour)');
ylabel('Frequency');
title('Distribution of Time of Charge');

subplot(3, 1, 3);
histogram(Day_of_Week, 7, 'FaceColor', 'g');
xlabel('Day of Week');
ylabel('Frequency');
title('Distribution of Day of Week');

% 2. Class Distribution
figure;
bar([1, 2, 3], histcounts(labels, 1:4), 'FaceColor', 'm');
xlabel('Class (1: <2 hrs, 2: 2-6 hrs, 3: >6 hrs)');
ylabel('Count');
title('Class Distribution');

% 3. Confusion Matrix
figure;
confusionchart(y_test, predictions, 'Title', 'Confusion Matrix');

% 4. Out-of-Bag Error Plot
figure;
oobErrorBaggedEnsemble = oobError(RandomForestModel);
plot(oobErrorBaggedEnsemble, 'LineWidth', 2);
xlabel('Number of Trees');
ylabel('Out-of-Bag Classification Error');
title('OOB Error vs. Number of Trees');

% 5. Feature Importance
figure;
bar(RandomForestModel.OOBPermutedPredictorDeltaError, 'FaceColor', 'c');
xlabel('Feature Index (1: Starting SOC, 2: Time, 3: Day of Week)');
ylabel('Importance');
title('Feature Importance');

% 6. Accuracy per Class
class_accuracies = zeros(3, 1);
for class = 1:3
    class_samples = y_test == class;
    class_accuracies(class) = sum(predictions(class_samples) == y_test(class_samples)) / sum(class_samples) * 100;
end
figure;
bar(class_accuracies, 'FaceColor', 'y');
set(gca, 'XTickLabel', {'Class 1: <2 hrs', 'Class 2: 2-6 hrs', 'Class 3: >6 hrs'});
ylabel('Accuracy (%)');
title('Accuracy per Class');
