function q = manualGuidedFilter(I, r, epsilon)
    I = double(I);

    % We find the local mean and variance of the guidance image which is
    % just the input image itself aka self-guidance explained in the paper
    mu_k = localMeanManual(I, r);
    meanI = localMeanManual(I.^2, r);
    varI = max(meanI - mu_k.^2, 0);

    % q_i = a_k * I_i + b_k.
    a = varI ./ (varI + epsilon);
    b = mu_k - a .* mu_k;

    % Average coefficients from overlapping windows
    meanA = localMeanManual(a, r);
    meanB = localMeanManual(b, r);

    % Apply the averaged local linear model
    q = meanA .* I + meanB;
    q = max(0, min(1, q));
end

function result = localMeanManual(A, r)
    [M, N] = size(A);
    result = zeros(M, N);
    for row = 1:M
        rowStart = max(1, row-r);
        rowEnd = min(M, row+r);
        for col = 1:N
            colStart = max(1, col-r);
            colEnd = min(N, col+r);

            neighborhood = A(rowStart:rowEnd, colStart:colEnd);
            result(row,col) = sum(neighborhood(:)) / numel(neighborhood);
        end
    end
end
