clc; clear; close all;

% Load grayscale image
img = im2double(imread('cameraman.tiff'));
[rows, cols] = size(img);

% Parameters
K = 3;  % K-means clusters
numAugmented = 100;
noiseVariance = 0.01;

% Initialize training data
XTrain = zeros(rows, cols, 1, numAugmented);
YTrain = zeros(rows, cols, 1, numAugmented);

% Create training pairs: noisy input, K-means filtered target
for i = 1:numAugmented
    % Add Gaussian noise
    noisyImg = imnoise(img, 'gaussian', 0, noiseVariance);

    % K-means Filter
    pixels = reshape(noisyImg, rows * cols, 1);
    [idx, centroids] = kmeans(pixels, K, 'MaxIter', 200, 'Replicates', 3);
    filteredImg = reshape(centroids(idx), rows, cols);

    % Store training pair
    XTrain(:,:,:,i) = noisyImg;
    YTrain(:,:,:,i) = filteredImg;
end

% Define denoising autoencoder with padding fixed
layers = [
    imageInputLayer([rows cols 1], 'Name', 'input', 'Normalization', 'none')
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer(2, 'Stride', 2, 'Padding', 'same', 'Name', 'maxpool1')
    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Padding', 'same', 'Name', 'maxpool2')
    transposedConv2dLayer(3, 16, 'Stride', 2, 'Cropping', 'same', 'Name', 'deconv1')
    reluLayer('Name', 'relu3')
    transposedConv2dLayer(3, 32, 'Stride', 2, 'Cropping', 'same', 'Name', 'deconv2')
    reluLayer('Name', 'relu4')
    convolution2dLayer(3, 1, 'Padding', 'same', 'Name', 'conv3')
    regressionLayer('Name', 'output')
];

% Training options with increased epochs
options = trainingOptions('adam', ...
    'MaxEpochs', 50, ...                    % Increased from 10 to 50
    'MiniBatchSize', 16, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false, ...
    'Plots', 'training-progress');

% Train the network
autoenc = trainNetwork(XTrain, YTrain, layers, options);

% Test on a new noisy image
testNoisy = imnoise(img, 'gaussian', 0, noiseVariance);
testInput = reshape(testNoisy, [rows cols 1]);
testDenoised = predict(autoenc, testInput);


% Convert to double if needed
testDenoised = im2double(testDenoised);
img = im2double(img);

% Calculate PSNR and SSIM
psnr_val = psnr(testDenoised, img);
ssim_val = ssim(testDenoised, img);

% Display metrics
fprintf('PSNR: %.4f dB\n', psnr_val);
fprintf('SSIM: %.4f\n', ssim_val);


% Display results
figure;
subplot(1,3,1); imshow(img); title('Original Image');
subplot(1,3,2); imshow(testNoisy); title('Noisy Image');
subplot(1,3,3); imshow(testDenoised); title('Denoised Output (Autoencoder)');
