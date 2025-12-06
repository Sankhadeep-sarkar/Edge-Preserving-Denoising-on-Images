function [avg_psnr, avg_ssim] = testDenoising(I, n_start, bandsV, bandsH, scale, bSmooth, gSigma)
    [rows, columns] = size(I);
    topRows = round(linspace(1, rows+1, bandsV + 1));
    leftColumns = round(linspace(1, columns+1, bandsH + 1));

    iters = 5;  % Fewer iterations to keep it fast
    psnr_vals = zeros(1, iters);
    ssim_vals = zeros(1, iters);

    n_factor = n_start;

    for j = 1:iters
        Gn = imnoise(I, "gaussian", n_factor);
        G = Gn;

        for row = 1 : length(topRows) - 1
            row1 = topRows(row);
            row2 = topRows(row + 1) - 1;
            for col = 1 : length(leftColumns) - 1
                col1 = leftColumns(col);
                col2 = leftColumns(col + 1) - 1;

                subImage = Gn(row1:row2, col1:col2);
                meanGray = mean(subImage(:));
                stdGray = std(double(subImage(:)));
                adaptiveThreshold = meanGray + scale * stdGray;

                mask = abs(subImage - meanGray) >= adaptiveThreshold;

                [subRows, subCols] = size(subImage);
                if subRows > 61 && subCols > 61
                    filteredSubImage = imbilatfilt(double(subImage), bSmooth, 15);
                else
                    filteredSubImage = imgaussfilt(double(subImage), gSigma);
                end

                subImage(mask) = filteredSubImage(mask);
                subImage = medfilt2(subImage, [5 5]);
                G(row1:row2, col1:col2) = subImage;
            end
        end

        psnr_vals(j) = psnr(G, I);
        ssim_vals(j) = ssim(G, I);
        n_factor = n_factor + 0.002;
    end

    avg_psnr = mean(psnr_vals);
    avg_ssim = mean(ssim_vals);
end
