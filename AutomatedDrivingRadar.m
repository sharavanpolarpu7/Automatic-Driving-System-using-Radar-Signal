%% AUTOMATED DRIVING SYSTEM USING RADAR - FULLY WORKING VERSION
clear all;
close all;
clc;

%% CHECK REQUIRED TOOLBOXES
requiredToolboxes = {'Phased Array System Toolbox', ...
                     'Automated Driving Toolbox', ...
                     'Deep Learning Toolbox', ...
                     'Statistics and Machine Learning Toolbox'};

fprintf('Checking required toolboxes...\n');
v = ver;
installedToolboxes = {v.Name};
for i = 1:length(requiredToolboxes)
    if any(strcmp(installedToolboxes, requiredToolboxes{i}))
        fprintf('✓ %s - Installed\n', requiredToolboxes{i});
    else
        warning('%s - NOT FOUND', requiredToolboxes{i});
    end
end
fprintf('\n');

%% 1. RADAR SYSTEM CONFIGURATION
function radarConfig = setupRadarSystem()
    c = physconst('LightSpeed');
    
    radarConfig.fc = 77e9;
    radarConfig.c = c;
    radarConfig.lambda = c/radarConfig.fc;
    radarConfig.range_max = 200;
    radarConfig.range_res = 1;
    radarConfig.vel_res = 0.5;
    radarConfig.v_max = 70;
    
    radarConfig.tm = 5.5 * range2time(radarConfig.range_max, c);
    radarConfig.bw = rangeres2bw(radarConfig.range_res, c);
    radarConfig.sweep_slope = radarConfig.bw / radarConfig.tm;
    radarConfig.fs = radarConfig.bw;
    
    fprintf('Radar system configured successfully\n');
    fprintf('Operating Frequency: %.2f GHz\n', radarConfig.fc/1e9);
    fprintf('Bandwidth: %.2f MHz\n', radarConfig.bw/1e6);
    fprintf('Max Range: %d m\n', radarConfig.range_max);
    fprintf('Range Resolution: %.2f m\n\n', radarConfig.range_res);
end

%% 2. DRIVING SCENARIO CREATION
function [scenario, egoVehicle, sensors] = createDrivingScenario()
    
    fprintf('Creating driving scenario...\n');
    
    scenario = drivingScenario('SampleTime', 0.1);
    roadCenters = [0 0; 200 0];
    road(scenario, roadCenters);
    
    egoVehicle = vehicle(scenario, 'ClassID', 1);
    egoVehicle.Position = [10 0 0];
    trajectory(egoVehicle, [10 0; 200 0], 60/3.6);
    
    targetVehicle1 = vehicle(scenario, 'ClassID', 1);
    targetVehicle1.Position = [50 0 0];
    trajectory(targetVehicle1, [50 0; 200 0], 40/3.6);
    
    targetVehicle2 = vehicle(scenario, 'ClassID', 1);
    targetVehicle2.Position = [80 0 0];
    trajectory(targetVehicle2, [80 0; 200 0], 50/3.6);
    
    sensors = struct();
    sensors.radar = radarDetectionGenerator('SensorIndex', 1);
    
    fprintf('✓ Driving scenario created\n');
    fprintf('  Road length: 200 m\n');
    fprintf('  Number of vehicles: 3\n\n');
end

%% 3. PROCESS RADAR DETECTIONS
function features = processRadarDetections(detections)
    
    numDetections = numel(detections);
    features = zeros(numDetections, 12);
    
    for i = 1:numDetections
        det = detections{i};
        meas = det.Measurement;
        
        if length(meas) >= 6
            x = meas(1);
            y = meas(2);
            vx = meas(4);
            vy = meas(5);
            
            range = sqrt(x^2 + y^2);
            azimuth = atan2d(y, x);
            rangeRate = (x*vx + y*vy) / (range + eps);
            
        elseif length(meas) >= 3
            range = meas(1);
            azimuth = meas(2);
            rangeRate = meas(3);
            
        elseif length(meas) >= 2
            range = meas(1);
            azimuth = meas(2);
            rangeRate = 0;
            
        else
            range = meas(1);
            azimuth = 0;
            rangeRate = 0;
        end
        
        if size(det.MeasurementNoise, 1) >= 3
            rangeStd = sqrt(abs(det.MeasurementNoise(1,1)));
            azimuthStd = sqrt(abs(det.MeasurementNoise(2,2)));
            rangeRateStd = sqrt(abs(det.MeasurementNoise(3,3)));
        else
            rangeStd = 0.5;
            azimuthStd = 1.0;
            rangeRateStd = 0.2;
        end
        
        snr = 20;
        lateral_distance = range * sind(azimuth);
        longitudinal_distance = range * cosd(azimuth);
        
        if rangeRate < -0.1
            ttc = -range / rangeRate;
            ttc = min(ttc, 100);
        else
            ttc = 100;
        end
        
        threat_level = calculateThreatLevel(range, rangeRate, azimuth);
        
        features(i, :) = [
            range, azimuth, rangeRate, snr, rangeStd, ...
            azimuthStd, rangeRateStd, lateral_distance, ...
            longitudinal_distance, ttc, threat_level, abs(rangeRate)
        ];
    end
end

function threat = calculateThreatLevel(range, rangeRate, azimuth)
    if range < 10
        dist_factor = 1.0;
    elseif range < 30
        dist_factor = 0.7;
    elseif range < 50
        dist_factor = 0.4;
    else
        dist_factor = 0.1;
    end
    
    if rangeRate > 0
        vel_factor = 0.1;
    elseif rangeRate > -5
        vel_factor = 0.5;
    else
        vel_factor = 1.0;
    end
    
    angle_factor = max(0, cosd(azimuth));
    threat = (dist_factor * 0.4 + vel_factor * 0.4 + angle_factor * 0.2);
    threat = max(0, min(1, threat));
end

%% 4. GENERATE TRAINING DATA
function [X, y] = generateTrainingData(numSamples)
    
    fprintf('Generating %d training samples...\n', numSamples);
    
    X = zeros(numSamples, 12);
    y = zeros(numSamples, 1);
    
    for i = 1:numSamples
        classLabel = randi([1, 5]);
        
        switch classLabel
            case 1  % Safe
                range = 80 + 100*rand();
                azimuth = -30 + 60*rand();
                rangeRate = -15 - 10*rand();
                snr = 15 + 10*rand();
                
            case 2  % Maintain Distance
                range = 40 + 40*rand();
                azimuth = -15 + 30*rand();
                rangeRate = -3 + 6*rand();
                snr = 20 + 10*rand();
                
            case 3  % Slow Down
                range = 15 + 25*rand();
                azimuth = -10 + 20*rand();
                rangeRate = -8 - 5*rand();
                snr = 25 + 10*rand();
                
            case 4  % Emergency Brake
                range = 5 + 10*rand();
                azimuth = -5 + 10*rand();
                rangeRate = -10 - 10*rand();
                snr = 30 + 10*rand();
                
            case 5  % Lane Change
                range = 30 + 30*rand();
                azimuth = -20 + 40*rand();
                rangeRate = -5 - 5*rand();
                snr = 20 + 10*rand();
        end
        
        rangeStd = 0.5 + 0.5*rand();
        azimuthStd = 1 + rand();
        rangeRateStd = 0.2 + 0.3*rand();
        lateral_distance = range * sind(azimuth);
        longitudinal_distance = range * cosd(azimuth);
        
        if rangeRate < 0
            ttc = -range / rangeRate;
        else
            ttc = 100;
        end
        
        threat_level = calculateThreatLevel(range, rangeRate, azimuth);
        
        X(i, :) = [range, azimuth, rangeRate, snr, rangeStd, ...
                   azimuthStd, rangeRateStd, lateral_distance, ...
                   longitudinal_distance, ttc, threat_level, abs(rangeRate)];
        y(i) = classLabel;
    end
    
    fprintf('✓ Training data generated\n\n');
end

%% 5. TRAIN SVM CLASSIFIER - FIXED VERSION
function [modelWrapper, accuracy, confMat] = trainSVMClassifier(X, y)
    
    fprintf('Training SVM classifier...\n');
    
    cv = cvpartition(y, 'HoldOut', 0.25);
    X_train = X(cv.training, :);
    y_train = y(cv.training);
    X_test = X(cv.test, :);
    y_test = y(cv.test);
    
    % Standardize features
    [X_train, mu, sigma] = zscore(X_train);
    X_test = (X_test - mu) ./ sigma;
    
    % Train SVM
    template = templateSVM(...
        'KernelFunction', 'rbf', ...
        'KernelScale', 'auto', ...
        'BoxConstraint', 1, ...
        'Standardize', false);
    
    svmModel = fitcecoc(X_train, y_train, ...
        'Learners', template, ...
        'ClassNames', 1:5, ...
        'Coding', 'onevsall');
    
    % Predict
    y_pred = predict(svmModel, X_test);
    accuracy = sum(y_pred == y_test) / length(y_test) * 100;
    confMat = confusionmat(y_test, y_pred);
    
    % Create wrapper struct to store model and normalization parameters
    modelWrapper = struct();
    modelWrapper.model = svmModel;
    modelWrapper.mu = mu;
    modelWrapper.sigma = sigma;
    
    fprintf('✓ SVM trained successfully\n');
    fprintf('  Accuracy: %.2f%%\n\n', accuracy);
end

%% 6. DECISION MAKING
function action = makeDecision(prediction, features, egoSpeed)
    
    action = struct();
    action.command = 'MAINTAIN';
    action.speedAdjustment = 0;
    action.brake = 0;
    action.laneChange = false;
    action.warningLevel = 'INFO';
    action.message = '';
    
    range = features(1);
    rangeRate = features(3);
    ttc = features(10);
    
    switch prediction
        case 1
            action.message = 'Clear road ahead';
        case 2
            action.command = 'ADJUST_SPEED';
            action.speedAdjustment = -10;
            action.message = sprintf('Maintain: %.1fm', range);
        case 3
            action.command = 'SLOW_DOWN';
            action.speedAdjustment = -30;
            action.message = sprintf('Slow: %.1fm', range);
            action.warningLevel = 'WARNING';
        case 4
            action.command = 'EMERGENCY_BRAKE';
            action.brake = 1.0;
            action.speedAdjustment = -100;
            action.message = sprintf('EMERGENCY! %.1fm', range);
            action.warningLevel = 'CRITICAL';
        case 5
            action.command = 'LANE_CHANGE';
            action.laneChange = true;
            action.speedAdjustment = -20;
            action.message = 'Lane change advised';
            action.warningLevel = 'WARNING';
    end
    
    if ttc < 2 && ttc > 0
        action.command = 'EMERGENCY_BRAKE';
        action.brake = 1.0;
        action.warningLevel = 'CRITICAL';
        action.message = sprintf('TTC: %.1fs!', ttc);
    end
end

%% 7. VISUALIZATION
function visualizeDetections(scenario, detections, action, features, iteration)
    
    persistent fig ax1 ax2 ax3 ax4 rangeHistory timeHistory
    
    if isempty(fig) || ~isvalid(fig)
        fig = figure('Position', [100 100 1400 800], 'Name', 'Automated Driving System');
        
        ax1 = subplot(2, 2, 1);
        title('Driving Scenario');
        
        ax2 = subplot(2, 2, 2);
        title('Radar Features');
        grid on;
        
        ax3 = subplot(2, 2, 3);
        title('Detection Range vs Time');
        xlabel('Time (s)');
        ylabel('Range (m)');
        grid on;
        ylim([0 100]);
        
        ax4 = subplot(2, 2, 4);
        axis off;
        
        rangeHistory = [];
        timeHistory = [];
    end
    
    plot(scenario, 'Parent', ax1);
    
    if ~isempty(features)
        bar(ax2, features / (max(abs(features)) + eps));
        title(ax2, 'Radar Features (Normalized)');
        grid(ax2, 'on');
    end
    
    if ~isempty(detections)
        currentTime = scenario.SimulationTime;
        det = detections{1};
        meas = det.Measurement;
        
        if length(meas) >= 6
            x = meas(1);
            y = meas(2);
            currentRange = sqrt(x^2 + y^2);
        else
            currentRange = meas(1);
        end
        
        rangeHistory = [rangeHistory; currentRange];
        timeHistory = [timeHistory; currentTime];
        
        plot(ax3, timeHistory, rangeHistory, 'b-', 'LineWidth', 2);
        xlabel(ax3, 'Time (s)');
        ylabel(ax3, 'Range (m)');
        title(ax3, 'Range to Nearest Object');
        grid(ax3, 'on');
    end
    
    cla(ax4);
    axis(ax4, [0 1 0 1]);
    
    switch action.warningLevel
        case 'INFO'
            bgColor = [0.8 1 0.8];
        case 'WARNING'
            bgColor = [1 1 0.8];
        case 'CRITICAL'
            bgColor = [1 0.8 0.8];
    end
    
    patch(ax4, [0 1 1 0], [0 0 1 1], bgColor, 'EdgeColor', 'none');
    
    text(0.5, 0.85, action.command, 'Parent', ax4, ...
        'HorizontalAlignment', 'center', 'FontSize', 18, 'FontWeight', 'bold');
    text(0.5, 0.65, action.message, 'Parent', ax4, ...
        'HorizontalAlignment', 'center', 'FontSize', 13);
    text(0.5, 0.45, sprintf('Speed: %d%%', action.speedAdjustment), ...
        'Parent', ax4, 'HorizontalAlignment', 'center', 'FontSize', 12);
    text(0.5, 0.25, sprintf('Brake: %.0f%%', action.brake*100), ...
        'Parent', ax4, 'HorizontalAlignment', 'center', 'FontSize', 12);
    
    drawnow limitrate;
end

%% 8. MAIN SIMULATION - UPDATED TO USE modelWrapper
function runSimulation(modelWrapper, scenario, egoVehicle, sensors)
    
    fprintf('=== Starting Simulation ===\n\n');
    
    egoSpeed = 60 / 3.6;
    iteration = 0;
    maxIterations = 100;
    
    while advance(scenario) && iteration < maxIterations
        
        iteration = iteration + 1;
        time = scenario.SimulationTime;
        
        try
            targets = targetPoses(egoVehicle);
            detections = sensors.radar(targets, time);
            
            if ~isempty(detections)
                features = processRadarDetections(detections);
                [~, idx] = min(features(:, 1));
                criticalFeatures = features(idx, :);
                
                % Standardize using stored parameters
                features_std = (criticalFeatures - modelWrapper.mu) ./ modelWrapper.sigma;
                
                % Predict using the model
                prediction = predict(modelWrapper.model, features_std);
                
                action = makeDecision(prediction, criticalFeatures, egoSpeed);
                
                fprintf('[%.1fs] %s | Range: %.1fm | %s\n', ...
                    time, action.command, criticalFeatures(1), action.message);
                
            else
                action = struct();
                action.command = 'MAINTAIN';
                action.message = 'No obstacles detected';
                action.speedAdjustment = 0;
                action.brake = 0;
                action.laneChange = false;
                action.warningLevel = 'INFO';
                criticalFeatures = [];
                
                fprintf('[%.1fs] No detections\n', time);
            end
            
            visualizeDetections(scenario, detections, action, criticalFeatures, iteration);
            
        catch ME
            fprintf('Error at iteration %d: %s\n', iteration, ME.message);
        end
        
        pause(0.1);
    end
    
    fprintf('\n=== Simulation Complete ===\n');
    fprintf('Total iterations: %d\n', iteration);
end

%% 9. MAIN FUNCTION - UPDATED
function main()
    
    fprintf('\n╔════════════════════════════════════════════╗\n');
    fprintf('║   AUTOMATED DRIVING SYSTEM USING RADAR   ║\n');
    fprintf('║        Machine Learning Integration       ║\n');
    fprintf('╚════════════════════════════════════════════╝\n\n');
    
    try
        radarConfig = setupRadarSystem();
        [scenario, egoVehicle, sensors] = createDrivingScenario();
        
        [X, y] = generateTrainingData(2000);
        [modelWrapper, accuracy, confMat] = trainSVMClassifier(X, y);
        
        figure('Name', 'SVM Performance');
        confusionchart(confMat, {'Safe', 'Maintain', 'Slow', 'Emergency', 'Lane'});
        title(sprintf('SVM Classification Accuracy: %.2f%%', accuracy));
        
        % --- FIXED: anchor to current working directory, use isfolder ---
        modelDir = fullfile(pwd, 'models');
        if ~isfolder(modelDir)
            mkdir(modelDir);
        end
        modelPath = fullfile(modelDir, 'svmModel.mat');
        save(modelPath, 'modelWrapper');
        fprintf('✓ Model saved to %s\n\n', modelPath);
        % ----------------------------------------------------------------
        
        runSimulation(modelWrapper, scenario, egoVehicle, sensors);
        
        fprintf('\n✓ Program completed successfully!\n');
        
    catch ME
        fprintf('\n❌ ERROR: %s\n', ME.message);
        fprintf('\nStack trace:\n');
        for k = 1:length(ME.stack)
            fprintf('  %s (line %d)\n', ME.stack(k).name, ME.stack(k).line);
        end
    end
end

main();
