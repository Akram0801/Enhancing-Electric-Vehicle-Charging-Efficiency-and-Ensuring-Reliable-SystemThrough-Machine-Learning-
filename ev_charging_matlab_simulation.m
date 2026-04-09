%% =========================================================
%  EV Charging Efficiency – MATLAB Simulation
%  Based on: "Enhancing EV Charging Efficiency and Ensuring
%  Reliable System Performance Through Machine Learning"
%  Authors: Dr. B. Rajesh Kumar et al.
%  M Kumarasamy College of Engineering, Karur, India
%% =========================================================
clc; clear; close all;
rng(42);   % reproducibility

%% ─────────────────────────────────────────────
%  1.  SYNTHETIC DATASET GENERATION
%% ─────────────────────────────────────────────
N = 1000;

starting_soc       = 10  + 80  * rand(N,1);          % % remaining
time_of_charge     =        23  * rand(N,1);          % hour (0-23)
day_of_week        = randi(7, N,1);                   % 1=Mon … 7=Sun
ambient_temp       = 25  + 10  * randn(N,1);          % °C
grid_load          = 0.3 + 0.7 * rand(N,1);           % normalised 0-1
electricity_price  = 0.05 + 0.25 * rand(N,1);         % $/kWh

% Session-duration class: 1 = <2h,  2 = 2-6h,  3 = >6h
duration_raw = (100 - starting_soc)*0.05 + grid_load*2 + 0.5*randn(N,1);
session_class = ones(N,1)*2;
session_class(duration_raw < 2) = 1;
session_class(duration_raw >= 6) = 3;

X = [starting_soc, time_of_charge, day_of_week, ...
     ambient_temp, grid_load, electricity_price];
y = session_class;

feat_names = {'Starting SOC','Time of Charge','Day of Week', ...
              'Ambient Temp','Grid Load','Electricity Price'};

fprintf('Dataset: %d samples, %d features\n', N, size(X,2));

%% ─────────────────────────────────────────────
%  2.  FEATURE DISTRIBUTION HISTOGRAMS
%% ─────────────────────────────────────────────
figure('Name','Feature Distributions','Position',[50 50 1100 600]);
sgtitle('Feature Distribution Histograms','FontWeight','bold','FontSize',13);
for k = 1:6
    subplot(2,3,k);
    histogram(X(:,k), 20, 'FaceColor',[0.27 0.51 0.71], ...
              'EdgeColor','white','FaceAlpha',0.85);
    title(feat_names{k},'FontSize',10);
    xlabel(feat_names{k}); ylabel('Frequency');
    grid on;
end

%% ─────────────────────────────────────────────
%  3.  CLASS DISTRIBUTION
%% ─────────────────────────────────────────────
class_counts = histcounts(y,[0.5 1.5 2.5 3.5]);
figure('Name','Class Distribution','Position',[50 50 500 380]);
b = bar(1:3, class_counts, 'FaceColor',[1 0 1], 'EdgeColor','k');
set(gca,'XTickLabel',{'Class 1 (<2h)','Class 2 (2-6h)','Class 3 (>6h)'});
title('Class Distribution','FontWeight','bold');
ylabel('Count');
for k=1:3
    text(k, class_counts(k)+5, num2str(class_counts(k)), ...
         'HorizontalAlignment','center','FontSize',10);
end
grid on;

%% ─────────────────────────────────────────────
%  4.  TRAIN / TEST SPLIT  (80/20)
%% ─────────────────────────────────────────────
cv      = cvpartition(y,'HoldOut',0.2);
X_train = X(cv.training,:);  y_train = y(cv.training);
X_test  = X(cv.test,:);      y_test  = y(cv.test);

% Z-score normalisation (for SVM/ANN)
mu  = mean(X_train);
sig = std(X_train);
Xtr_s = (X_train - mu) ./ sig;
Xte_s = (X_test  - mu) ./ sig;

%% ─────────────────────────────────────────────
%  5.  OOB ERROR vs NUMBER OF TREES  (Random Forest)
%% ─────────────────────────────────────────────
fprintf('\nTraining Random Forest (OOB sweep)…\n');
tree_range = 5:5:100;
oob_err    = zeros(size(tree_range));

for idx = 1:numel(tree_range)
    nt = tree_range(idx);
    rf_tmp = TreeBagger(nt, X_train, y_train, ...
                        'OOBPrediction','On', ...
                        'Method','classification');
    oob_err(idx) = oob(rf_tmp);   % scalar OOB error
end

figure('Name','OOB Error vs Trees','Position',[50 50 650 380]);
plot(tree_range, oob_err, '-o','Color',[0.18 0.45 0.69],'LineWidth',1.8, ...
     'MarkerFaceColor',[0.18 0.45 0.69],'MarkerSize',5);
title('OOB Error vs. Number of Trees','FontWeight','bold');
xlabel('Number of Trees'); ylabel('Out-of-Bag Error');
grid on;

%% ─────────────────────────────────────────────
%  6.  FINAL RANDOM FOREST (100 trees)
%% ─────────────────────────────────────────────
fprintf('Training final Random Forest (100 trees)…\n');
rf = TreeBagger(100, X_train, y_train, ...
                'OOBPrediction','On', ...
                'OOBPredictorImportance','On', ...
                'Method','classification');

y_pred_rf_cell = predict(rf, X_test);
y_pred_rf = cellfun(@(s) str2double(s), y_pred_rf_cell);

rf_acc = mean(y_pred_rf == y_test)*100;
fprintf('Random Forest Accuracy: %.2f%%\n', rf_acc);

%% ─────────────────────────────────────────────
%  7.  FEATURE IMPORTANCE
%% ─────────────────────────────────────────────
importances = rf.OOBPermutedPredictorDeltaError;

figure('Name','Feature Importance','Position',[50 50 700 380]);
bar(importances, 'FaceColor',[0.18 0.45 0.69], 'EdgeColor','k');
set(gca,'XTickLabel', feat_names, 'XTickLabelRotation', 25);
title('Feature Importance (Random Forest – OOB Permutation)','FontWeight','bold');
ylabel('Mean Decrease in Accuracy');
grid on;

%% ─────────────────────────────────────────────
%  8.  CONFUSION MATRIX
%% ─────────────────────────────────────────────
cm = confusionmat(y_test, y_pred_rf);

figure('Name','Confusion Matrix','Position',[50 50 450 380]);
confusionchart(y_test, y_pred_rf, ...
    'RowSummary','row-normalized', ...
    'ColumnSummary','column-normalized', ...
    'Title','Confusion Matrix – Random Forest');

%% ─────────────────────────────────────────────
%  9.  ACCURACY PER CLASS
%% ─────────────────────────────────────────────
per_class_acc = diag(cm) ./ sum(cm,2) * 100;

figure('Name','Accuracy per Class','Position',[50 50 500 380]);
bar(1:3, per_class_acc, 'FaceColor',[1 0.85 0], 'EdgeColor','k');
set(gca,'XTickLabel',{'Class 1 (<2h)','Class 2 (2-6h)','Class 3 (>6h)'});
title('Accuracy per Class','FontWeight','bold');
ylabel('Accuracy (%)'); ylim([0 100]);
for k=1:3
    text(k, per_class_acc(k)+1, sprintf('%.1f%%',per_class_acc(k)), ...
         'HorizontalAlignment','center','FontSize',10);
end
grid on;

%% ─────────────────────────────────────────────
%  10. SVM CLASSIFIER
%% ─────────────────────────────────────────────
fprintf('\nTraining SVM…\n');
svm_mdl = fitcecoc(Xtr_s, y_train);   % one-vs-one multiclass SVM
y_pred_svm = predict(svm_mdl, Xte_s);
svm_acc = mean(y_pred_svm == y_test)*100;
fprintf('SVM Accuracy: %.2f%%\n', svm_acc);

%% ─────────────────────────────────────────────
%  11. ANN (feed-forward, 2 hidden layers)
%% ─────────────────────────────────────────────
fprintf('\nTraining ANN…\n');
net = patternnet([64 32]);
net.trainParam.showWindow  = false;
net.trainParam.epochs      = 300;
net.divideParam.trainRatio = 0.8;
net.divideParam.valRatio   = 0.1;
net.divideParam.testRatio  = 0.1;

% patternnet requires one-hot targets
y_onehot = full(ind2vec(y_train'));    % 3×N_train
[net, ~] = train(net, Xtr_s', y_onehot);

y_raw_ann  = net(Xte_s');
[~, y_pred_ann] = max(y_raw_ann);
ann_acc = mean(y_pred_ann' == y_test)*100;
fprintf('ANN Accuracy: %.2f%%\n', ann_acc);

%% ─────────────────────────────────────────────
%  12. SoC ESTIMATION (time-series ANN)
%% ─────────────────────────────────────────────
t_min  = (0:119)';                     % minutes
soc_true = 20 + 60*(1 - exp(-t_min/60)) + 0.5*randn(120,1);
voltage  = 3.0 + 1.2*(soc_true/100)    + 0.02*randn(120,1);
current  = 10  - 8  *(soc_true/100)    + 0.1 *randn(120,1);
temp_bat = 25  + 0.05*t_min            + 0.2 *randn(120,1);

X_soc = [voltage, current, temp_bat, t_min];
% Normalise
mu2  = mean(X_soc); sig2 = std(X_soc);
X_soc_n = (X_soc - mu2) ./ sig2;

net_soc = fitnet([64 32]);
net_soc.trainParam.showWindow = false;
net_soc.trainParam.epochs     = 500;
[net_soc, ~] = train(net_soc, X_soc_n', soc_true');
soc_pred = net_soc(X_soc_n')';

figure('Name','SoC Estimation','Position',[50 50 850 380]);
plot(t_min, soc_true, 'b-',  'LineWidth',2, 'DisplayName','Actual SoC');
hold on;
plot(t_min, soc_pred, 'r--', 'LineWidth',2, 'DisplayName','ANN Predicted SoC');
title('Battery SoC Estimation using ANN','FontWeight','bold');
xlabel('Time (minutes)'); ylabel('State of Charge (%)');
legend; grid on;

%% ─────────────────────────────────────────────
%  13. ENERGY CONSUMPTION PREDICTION
%% ─────────────────────────────────────────────
t_e = (0:99)';
energy_actual = 10 + 0.3*t_e + 5*sin(2*pi*t_e/50) + 0.8*randn(100,1);

t_e_n = (t_e - mean(t_e)) / std(t_e);   % normalise input

net_en = fitnet([32 16]);
net_en.trainParam.showWindow = false;
net_en.trainParam.epochs     = 500;
[net_en, ~] = train(net_en, t_e_n', energy_actual');
energy_pred = net_en(t_e_n')';

figure('Name','Energy Prediction','Position',[50 50 850 380]);
plot(t_e, energy_actual, 'b-',  'LineWidth',2, 'DisplayName','Actual Energy (kWh)');
hold on;
plot(t_e, energy_pred,   'r--', 'LineWidth',2, 'DisplayName','Predicted Energy (kWh)');
title('Energy Consumption Prediction (ANN)','FontWeight','bold');
xlabel('Time Step'); ylabel('Energy (kWh)');
legend; grid on;

%% ─────────────────────────────────────────────
%  14. GRID LOAD BALANCING
%% ─────────────────────────────────────────────
hours = (0:23)';
base_load      = 50 + 30*sin(pi*(hours-6)/12);
unmanaged_ev   = base_load + 20*(0.5 + rand(24,1));
ml_managed_ev  = base_load +  8*(0.5 + rand(24,1));

figure('Name','Grid Load Balancing','Position',[50 50 900 420]);
plot(hours, base_load,    'k-',  'LineWidth',2, 'DisplayName','Base Grid Load');
hold on;
plot(hours, unmanaged_ev, 'r--', 'LineWidth',2, 'DisplayName','Unmanaged EV Charging');
plot(hours, ml_managed_ev,'g-',  'LineWidth',2, 'DisplayName','ML-Managed Charging');
fill([hours; flipud(hours)],[ones(24,1)*80; ones(24,1)*100], ...
     'r','FaceAlpha',0.08,'EdgeColor','none','DisplayName','Overload Zone');
title('Grid Load Balancing: ML-Managed vs Unmanaged EV Charging','FontWeight','bold');
xlabel('Hour of Day'); ylabel('Grid Load (MW)');
legend; xlim([0 23]); grid on;

%% ─────────────────────────────────────────────
%  15. MODEL COMPARISON BAR CHART
%% ─────────────────────────────────────────────
model_names = {'Random Forest','SVM','ANN'};
accuracies  = [rf_acc, svm_acc, ann_acc];

figure('Name','Model Comparison','Position',[50 50 560 380]);
b = bar(1:3, accuracies, 'FaceColor',[0.18 0.55 0.34], 'EdgeColor','k');
set(gca,'XTickLabel', model_names);
title('ML Model Accuracy Comparison','FontWeight','bold');
ylabel('Accuracy (%)'); ylim([0 100]);
for k=1:3
    text(k, accuracies(k)+0.5, sprintf('%.1f%%', accuracies(k)), ...
         'HorizontalAlignment','center', 'FontSize',10);
end
grid on;

%% ─────────────────────────────────────────────
%  SUMMARY
%% ─────────────────────────────────────────────
fprintf('\n══════════════════════════════════════\n');
fprintf('         SIMULATION SUMMARY\n');
fprintf('══════════════════════════════════════\n');
fprintf('  Random Forest Accuracy : %.2f%%\n', rf_acc);
fprintf('  SVM Accuracy           : %.2f%%\n', svm_acc);
fprintf('  ANN Accuracy           : %.2f%%\n', ann_acc);
fprintf('  OOB Error (RF, 100 t)  : %.4f\n',  oob(rf));
fprintf('  Class distribution     : %d | %d | %d\n', class_counts);
fprintf('  Per-class accuracy     : %.1f%% | %.1f%% | %.1f%%\n', ...
        per_class_acc(1), per_class_acc(2), per_class_acc(3));
fprintf('══════════════════════════════════════\n');
fprintf('All figures generated.\n');
