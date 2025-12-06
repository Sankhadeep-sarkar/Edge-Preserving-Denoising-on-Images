clc; clear; close all;

% Load Image
image_path = 'salt_pepper.jpg';
if ~exist(image_path, 'file')
    error('Image file not found. Please check the file path.');
end

img = imread(image_path);

% Convert to uint8 if necessary
if ~isa(img, 'uint8')
    img = uint8(img);
end

% Add Salt & Pepper Noise
noisy_img = img;
[M, N, C] = size(img);
num_noise_pixels = round(0.05 * M * N);

for channel = 1:C
    noise_indices = randperm(M * N, num_noise_pixels);
    [rows, cols] = ind2sub([M, N], noise_indices); % Convert to row-column indices
    
    for k = 1:num_noise_pixels
        noisy_img(rows(k), cols(k), channel) = randi([0, 255]); % Assign random noise
    end
end

% Median Filtering
median_filtered_img = noisy_img;
for channel = 1:C
    for i = 2:M-1
        for j = 2:N-1
            neighborhood = double(noisy_img(i-1:i+1, j-1:j+1, channel)); % Convert to double
            median_filtered_img(i, j, channel) = median(neighborhood(:)); 
        end
    end
end
median_filtered_img = uint8(median_filtered_img); % Convert back to uint8

% Mean Filtering
mean_filtered_img = noisy_img;
for channel = 1:C
    for i = 2:M-1
        for j = 2:N-1
            neighborhood = double(noisy_img(i-1:i+1, j-1:j+1, channel)); % Convert to double
            mean_filtered_img(i, j, channel) = mean(neighborhood(:));
        end
    end
end
mean_filtered_img = uint8(mean_filtered_img); % Convert back to uint8

% Mode Filtering
mode_filtered_img = noisy_img;
for channel = 1:C
    for i = 2:M-1
        for j = 2:N-1
            neighborhood = double(noisy_img(i-1:i+1, j-1:j+1, channel)); % Convert to double
            mode_filtered_img(i, j, channel) = mode(neighborhood(:));
        end
    end
end
mode_filtered_img = uint8(mode_filtered_img); % Convert back to uint8

% Display Results
figure;

subplot(2, 4, 1);
imshow(img);
title('Original Image');

subplot(2, 4, 5);
imhist(img);
title('Histogram (Original)');

subplot(2, 4, 2);
imshow(noisy_img);
title('Noisy Image');

subplot(2, 4, 6);
imhist(noisy_img);
title('Histogram (Noisy)');

subplot(2, 4, 3);
imshow(median_filtered_img);
title('Median Filtered Image');

subplot(2, 4, 7);
imhist(median_filtered_img);
title('Histogram (Median)');

subplot(2, 4, 4);
imshow(mean_filtered_img);
title('Mean Filtered Image');

subplot(2, 4, 8);
imhist(mean_filtered_img);
title('Histogram (Mean)');

% Display Mode Filtered Image
figure;
subplot(1, 2, 1);
imshow(mode_filtered_img);
title('Mode Filtered Image');

subplot(1, 2, 2);
imhist(mode_filtered_img);
title('Histogram (Mode)');