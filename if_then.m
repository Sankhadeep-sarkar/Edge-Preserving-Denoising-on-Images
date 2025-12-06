img = im2double(rgb2gray(imread("abstract-monotone-memphis.tiff")));
noisy_img = imnoise(img, 'gaussian', 0, 0.005); 

kernel_size = 3;
delta_values = 0:0.01:0.5; 
ssim_values = zeros(size(delta_values)); 
psnr_values = zeros(size(delta_values)); 
mae_values = zeros(size(delta_values));  

 
function filtered_img = if_then_filter(noisy_img, kernel_size, delta)
    [rows, cols] = size(noisy_img);
    pad_size = floor(kernel_size/2);
    padded_img = padarray(noisy_img, [pad_size, pad_size], 'symmetric');
    filtered_img = noisy_img; 

    for i = 1:rows
        for j = 1:cols
            kernel = padded_img(i:i+2*pad_size, j:j+2*pad_size);
            mean_val = mean(kernel(:));
            pixel_val = noisy_img(i, j);

            if abs(pixel_val - mean_val) > delta
                filtered_img(i, j) = mean_val;
            else
                filtered_img(i, j) = pixel_val;
            end
        end
    end
end

 
for idx = 1:length(delta_values)
    delta = delta_values(idx);
    filtered_img = if_then_filter(noisy_img, kernel_size, delta);
    
 
    ssim_values(idx) = ssim(filtered_img, img);
    psnr_values(idx) = psnr(filtered_img, img);
    mae_values(idx) = mean(abs(filtered_img(:) - img(:))); 
end

 
figure;
yyaxis left;
plot(delta_values, ssim_values, '-o', 'LineWidth', 2, 'MarkerSize', 5);
ylabel('SSIM Value');
ylim([0 1]);

yyaxis right;
plot(delta_values, psnr_values, '-s', 'LineWidth', 2, 'MarkerSize', 5);
ylabel('PSNR Value (dB)');

xlabel('Delta Value');
title('SSIM and PSNR vs Delta');
grid on;
legend('SSIM', 'PSNR');

figure;
plot(delta_values, mae_values, '-d', 'LineWidth', 2, 'MarkerSize', 5, 'Color', 'r');
xlabel('Delta Value');
ylabel('Mean Absolute Error (MAE)');
title('MAE vs Delta');
grid on;
legend('MAE');