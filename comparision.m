% Read and add Gaussian noise
img = im2double(rgb2gray(imread("abstract-monotone-memphis.tiff")));
noisy_img = imnoise(img, "gaussian", 0, 0.005);

% Parameters for Gaussian filter
sigma = 0.5; 
pad_size_3x3 = floor(3 / 2);  % Padding for 3x3 filter
pad_size_5x5 = floor(5 / 2);  % Padding for 5x5 filter

% Create Gaussian kernels (3x3 and 5x5)
[x_3x3, y_3x3] = meshgrid(-pad_size_3x3:pad_size_3x3, -pad_size_3x3:pad_size_3x3);
gaussian_kernel_3x3 = exp(-(x_3x3.^2 + y_3x3.^2) / (2 * sigma^2));
gaussian_kernel_3x3 = gaussian_kernel_3x3 / sum(gaussian_kernel_3x3(:));  % Normalize

[x_5x5, y_5x5] = meshgrid(-pad_size_5x5:pad_size_5x5, -pad_size_5x5:pad_size_5x5);
gaussian_kernel_5x5 = exp(-(x_5x5.^2 + y_5x5.^2) / (2 * sigma^2));
gaussian_kernel_5x5 = gaussian_kernel_5x5 / sum(gaussian_kernel_5x5(:));  % Normalize

% Apply the filters
filtered_img_3x3_twice = conv2(conv2(noisy_img, gaussian_kernel_3x3, 'same'), gaussian_kernel_3x3, 'same');
filtered_img_5x5_once = conv2(noisy_img, gaussian_kernel_5x5, 'same');

% Calculate SSIM, PSNR, and MAE for both filtered images
ssim_3x3 = ssim(filtered_img_3x3_twice, img);
psnr_3x3 = psnr(filtered_img_3x3_twice, img);
mae_3x3 = mean(abs(filtered_img_3x3_twice(:) - img(:)));

ssim_5x5 = ssim(filtered_img_5x5_once, img);
psnr_5x5 = psnr(filtered_img_5x5_once, img);
mae_5x5 = mean(abs(filtered_img_5x5_once(:) - img(:)));

% Display the results
fprintf('3x3 Filtered (Applied Twice):\n');
fprintf('SSIM: %.4f, PSNR: %.2f dB, MAE: %.4f\n', ssim_3x3, psnr_3x3, mae_3x3);

fprintf('\n5x5 Filtered (Applied Once):\n');
fprintf('SSIM: %.4f, PSNR: %.2f dB, MAE: %.4f\n', ssim_5x5, psnr_5x5, mae_5x5);
