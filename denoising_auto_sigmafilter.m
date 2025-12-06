clc; clear; close all;

% Load grayscale image
I = imread("cameraman.tif");
I = im2double(I);   % Convert to double precision [0,1]
I_orig = I;

% Parameters
n_factor = 0.02;              % Gaussian noise variance
kernel_size = 3;              % Window size for adaptive sigma
numAugmented = 100;           % Training set size

[rows, cols] = size(I);

% Initialize training data
XTrain = zeros(rows, cols, 1, numAugmented);
YTrain = zeros(rows, cols, 1, numAugmented);

% Generate training dataset
for i = 1:numAugmented
    % Add Gaussian noise
    I_noisy = imnoise(I_orig, 'gaussian', 0, n_factor);

    % Apply adaptive sigma filter
    filtered_img = adaptive_sigma_filter(I_noisy, kernel_size);

    XTrain(:,:,:,i) = I_noisy;
    YTrain(:,:,:,i) = filtered_img;
end

% Define autoencoder architecture
layers = [
    imageInputLayer([rows cols 1], 'Name', 'input', 'Normalization', 'none')
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'maxpool1')
    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'maxpool2')
    transposedConv2dLayer(3, 16, 'Stride', 2, 'Cropping', 'same', 'Name', 'deconv1')
    reluLayer('Name', 'relu3')
    transposedConv2dLayer(3, 32, 'Stride', 2, 'Cropping', 'same', 'Name', 'deconv2')
    reluLayer('Name', 'relu4')
    convolution2dLayer(3, 1, 'Padding', 'same', 'Name', 'conv3')
    regressionLayer('Name', 'output')
];

% Set execution environment
gpuInfo = gpuDevice;
execEnv = 'cpu';
if gpuInfo.DeviceSupported
    execEnv = 'gpu';
    fprintf('Training on GPU: %s\n', gpuInfo.Name);
else
    fprintf('No compatible GPU found. Training on CPU.\n');
end

% Training options (increased MaxEpochs to 50)
options = trainingOptions('adam', ...
    'MaxEpochs', 50, ...
    'MiniBatchSize', 16, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', execEnv);

% Train the network
autoenc = trainNetwork(XTrain, YTrain, layers, options);

% Test on a new noisy image
testNoisy = imnoise(I_orig, 'gaussian', 0, n_factor);
testInput = reshape(testNoisy, [rows cols 1]);
testDenoised = predict(autoenc, testInput);

% Compute metrics
testDenoised = im2double(testDenoised);
psnr_val = psnr(testDenoised, I_orig);
ssim_val = ssim(testDenoised, I_orig);

fprintf('PSNR: %.4f dB\n', psnr_val);
fprintf('SSIM: %.4f\n', ssim_val);

% Display images
figure;
subplot(1,3,1); imshow(I_orig); title('Original Image');
subplot(1,3,2); imshow(testNoisy); title('Noisy Image');
subplot(1,3,3); imshow(testDenoised); title('Autoencoder Output');

% --------------------------------------
% Adaptive Sigma Filter Function
function filtered_img = adaptive_sigma_filter(noisy_img, kernel_size)
    [rows, cols] = size(noisy_img);
    pad = floor(kernel_size / 2);
    padded = padarray(noisy_img, [pad pad], 'symmetric');
    filtered_img = zeros(rows, cols);

    for i = 1:rows
        for j = 1:cols
            window = padded(i:i+2*pad, j:j+2*pad);
            center_val = padded(i+pad, j+pad);
            local_std = std(window(:));
            mask = abs(window - center_val) < local_std;
            selected = window(mask);
            if isempty(selected)
                filtered_img(i,j) = center_val;  % fallback
            else
                filtered_img(i,j) = mean(selected);
            end
        end
    end
end
