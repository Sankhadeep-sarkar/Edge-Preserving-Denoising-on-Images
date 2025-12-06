clc; clear; close all;

% Step 1: Load and preprocess image
img = imread('cameraman.tif'); % Built-in image
img = im2double(img); % Normalize to [0,1]

% Step 2: Add Gaussian noise
noise_sigma = 0.001; % Low noise level
noisy_img = imnoise(img, 'gaussian', 0, noise_sigma);

% Predefined kernels
mean_kernel = fspecial('average', [3 3]);
gaussian_kernel = fspecial('gaussian', [3 3], 0.5);

% Prepare result storage
filter_names = {'Mean', 'Median', 'Mode', 'Sigma', 'K-means', 'Gaussian'};
PSNR_values = zeros(1, 6);
SSIM_values = zeros(1, 6);

% === 1. Mean Filter ===
mean_filtered = imfilter(noisy_img, mean_kernel, 'symmetric');
PSNR_values(1) = psnr(mean_filtered, img);
SSIM_values(1) = ssim(mean_filtered, img);

figure;
subplot(1,3,1), imshow(img), title('Original');
subplot(1,3,2), imshow(noisy_img), title('Noisy');
subplot(1,3,3), imshow(mean_filtered), title('Mean Filtered');
sgtitle(sprintf('Mean Filter — PSNR: %.2f dB, SSIM: %.4f', PSNR_values(1), SSIM_values(1)));

% === 2. Median Filter ===
median_filtered = medfilt2(noisy_img, [3 3]);
PSNR_values(2) = psnr(median_filtered, img);
SSIM_values(2) = ssim(median_filtered, img);

figure;
subplot(1,3,1), imshow(img), title('Original');
subplot(1,3,2), imshow(noisy_img), title('Noisy');
subplot(1,3,3), imshow(median_filtered), title('Median Filtered');
sgtitle(sprintf('Median Filter — PSNR: %.2f dB, SSIM: %.4f', PSNR_values(2), SSIM_values(2)));

% === 3. Mode Filter ===
mode_filtered = zeros(size(noisy_img));
bins = 50;
for i = 2:size(noisy_img,1)-1
    for j = 2:size(noisy_img,2)-1
        window = noisy_img(i-1:i+1, j-1:j+1);
        [counts, edges] = histcounts(window(:), bins);
        [~, idx] = max(counts);
        mode_filtered(i,j) = (edges(idx) + edges(idx+1))/2;
    end
end
PSNR_values(3) = psnr(mode_filtered, img);
SSIM_values(3) = ssim(mode_filtered, img);

figure;
subplot(1,3,1), imshow(img), title('Original');
subplot(1,3,2), imshow(noisy_img), title('Noisy');
subplot(1,3,3), imshow(mode_filtered), title('Mode Filtered');
sgtitle(sprintf('Mode Filter — PSNR: %.2f dB, SSIM: %.4f', PSNR_values(3), SSIM_values(3)));

% === 4. Sigma Filter ===
sigma_filtered = zeros(size(noisy_img));
sigma_param = 0.1; k_param = 2;
padded = padarray(noisy_img, [1 1], 'symmetric');
for i = 2:size(padded,1)-1
    for j = 2:size(padded,2)-1
        window = padded(i-1:i+1, j-1:j+1);
        center = padded(i,j);
        weights = abs(window - center) <= k_param * sigma_param;
        if sum(weights(:)) > 0
            sigma_filtered(i-1,j-1) = sum(window(:) .* weights(:)) / sum(weights(:));
        else
            sigma_filtered(i-1,j-1) = center;
        end
    end
end
PSNR_values(4) = psnr(sigma_filtered, img);
SSIM_values(4) = ssim(sigma_filtered, img);

figure;
subplot(1,3,1), imshow(img), title('Original');
subplot(1,3,2), imshow(noisy_img), title('Noisy');
subplot(1,3,3), imshow(sigma_filtered), title('Sigma Filtered');
sgtitle(sprintf('Sigma Filter — PSNR: %.2f dB, SSIM: %.4f', PSNR_values(4), SSIM_values(4)));

% === 5. K-means Filter ===
k = 5;
k_means_filtered = zeros(size(noisy_img));
for i = 2:size(padded,1)-1
    for j = 2:size(padded,2)-1
        window = padded(i-1:i+1, j-1:j+1);
        vec = window(:);
        centers = linspace(min(vec), max(vec), k);
        for iter = 1:5
            distances = abs(vec - centers);
            [~, labels] = min(distances, [], 2);
            for c = 1:k
                if any(labels == c)
                    centers(c) = mean(vec(labels == c));
                end
            end
        end
        [~, center_label] = min(abs(padded(i,j) - centers));
        k_means_filtered(i-1,j-1) = centers(center_label);
    end
end
k_means_filtered = imgaussfilt(k_means_filtered, 0.5);
PSNR_values(5) = psnr(k_means_filtered, img);
SSIM_values(5) = ssim(k_means_filtered, img);

figure;
subplot(1,3,1), imshow(img), title('Original');
subplot(1,3,2), imshow(noisy_img), title('Noisy');
subplot(1,3,3), imshow(k_means_filtered), title('K-means Filtered');
sgtitle(sprintf('K-means Filter — PSNR: %.2f dB, SSIM: %.4f', PSNR_values(5), SSIM_values(5)));

% === 6. Gaussian Filter ===
gaussian_filtered = imfilter(noisy_img, gaussian_kernel, 'symmetric');
PSNR_values(6) = psnr(gaussian_filtered, img);
SSIM_values(6) = ssim(gaussian_filtered, img);

figure;
subplot(1,3,1), imshow(img), title('Original');
subplot(1,3,2), imshow(noisy_img), title('Noisy');
subplot(1,3,3), imshow(gaussian_filtered), title('Gaussian Filtered');
sgtitle(sprintf('Gaussian Filter — PSNR: %.2f dB, SSIM: %.4f', PSNR_values(6), SSIM_values(6)));

% === Summary Table ===
T = table(filter_names', PSNR_values', SSIM_values', ...
    'VariableNames', {'Filter', 'PSNR', 'SSIM'});
disp('Comparison Table of Filters:');
disp(T);
