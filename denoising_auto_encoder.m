clc; clear; close all;

% Load grayscale image
I = imread("cameraman.tif");
I = im2double(I);   % Convert to double precision [0,1]
I_orig = I;

% Parameters
n_factor = 0.001;               % Gaussian noise variance
numAugmented = 100;           % Number of training samples

[rows, cols] = size(I);

% Initialize training data arrays
XTrain = zeros(rows, cols, 1, numAugmented);
YTrain = zeros(rows, cols, 1, numAugmented);

% Create training dataset (noisy inputs, clean targets)
for i = 1:numAugmented
    I_noisy = imnoise(I_orig, 'gaussian', 0, n_factor);
    XTrain(:, :, 1, i) = I_noisy;
    YTrain(:, :, 1, i) = I_orig;
end

% Define denoising autoencoder architecture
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

% Force training on GPU if available
if gpuDeviceCount > 0
    execEnv = 'gpu';
    fprintf('Training forced on GPU.\n');
else
    execEnv = 'cpu';
    fprintf('GPU not available, training on CPU.\n');
end

% Training options
options = trainingOptions('adam', ...
    'MaxEpochs', 200, ...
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

% If training was on GPU, transfer the input to GPU
if strcmp(execEnv, 'gpu')
    testInput = gpuArray(testInput);
end

% Denoise the image using the trained autoencoder
testDenoised = predict(autoenc, testInput);

% Transfer the result back to CPU if it was on GPU
if strcmp(execEnv, 'gpu')
    testDenoised = gather(testDenoised);
end

% Ensure both are double for PSNR/SSIM
testDenoised = im2double(testDenoised);
I_orig = im2double(I_orig);

% Calculate PSNR and SSIM
psnr_val = psnr(testDenoised, I_orig);
ssim_val = ssim(testDenoised, I_orig);

fprintf('PSNR: %.4f dB\n', psnr_val);
fprintf('SSIM: %.4f\n', ssim_val);

% Display results
figure;
subplot(1,3,1); imshow(I_orig); title('Original Image');
subplot(1,3,2); imshow(testNoisy); title('Noisy Image');
subplot(1,3,3); imshow(testDenoised); title('Denoised Output (Autoencoder)');
