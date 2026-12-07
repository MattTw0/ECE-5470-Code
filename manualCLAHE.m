function output = manualCLAHE(V, numTiles, clipLimit)
    % M, N are the size of V, we saved the number of rows and tiles into
    % tileRows and tileCols, numBins is just the number of bins or
    % intensity values
    V = double(V);
    [M, N] = size(V);
    tileRows = numTiles(1);
    tileCols = numTiles(2);
    numBins = 256;
    
    % Divide the image into tiles, including any uneven edge tiles,
    % rowEdges and colEdges represent where all the edges of each column and
    % row are and rowCenters and colCenters help us locate the center of
    % each tile when we do bilinear interpolation later
    rowEdges = round(linspace(0, M, tileRows + 1));
    colEdges = round(linspace(0, N, tileCols + 1));
    rowCenters = zeros(tileRows, 1);
    colCenters = zeros(tileCols, 1);

    for tr = 1:tileRows
        rowCenters(tr) = (rowEdges(tr) + 1 + rowEdges(tr+1)) / 2;
    end
    for tc = 1:tileCols
        colCenters(tc) = (colEdges(tc) + 1 + colEdges(tc+1)) / 2;
    end

    % We store one intensity mapping for each tile.
    tileMaps = zeros(numBins, tileRows, tileCols);

    for tr = 1:tileRows
        rows = (rowEdges(tr)+1):rowEdges(tr+1);

        for tc = 1:tileCols
            cols = (colEdges(tc)+1):colEdges(tc+1);
            block = V(rows, cols);
            pixelCount = numel(block);

            % Build the 256-bin histogram explicitly for a given tile,
            % essentially we are doing histogram calculation like in class
            % but this time for the tile
            binIndex = min(numBins, floor(block(:)*numBins) + 1);
            histogram = zeros(numBins, 1);
            for k = 1:pixelCount
                bin = binIndex(k);
                histogram(bin) = histogram(bin) + 1;
            end

            % Clip histogram peaks to limit local contrast enhancement.
            % At least ceil(pixelCount/numBins) counts per bin are allowed,
            % so redistributing all pixel counts remains possible. We then
            % count the number of bins exceeding the threshold and save it
            % in excess and clip the histogram so any bins higher than the
            % clipCount are clipped
            clipCount = max(ceil(pixelCount/numBins), ...
                            ceil(clipLimit*pixelCount));
            excess = sum(max(histogram - clipCount, 0));
            histogram = min(histogram, clipCount);

            % Redistribute excess counts while respecting the clip count.
            % We enter while loop that redistributes the leftover counts
            % into bins that have space for it without overflowing them.
            % One thing to note, the bins that these counts are put into is
            % the first available one found and there is non algorithm in
            % place to try and place them in a specific bin.  
            while excess > 0
                available = find(histogram < clipCount);
                if isempty(available)
                    break;
                end

                perBin = floor(excess / numel(available));
                if perBin > 0
                    additions = min(clipCount - histogram(available), perBin);
                    histogram(available) = histogram(available) + additions;
                    excess = excess - sum(additions);
                end

                if excess > 0
                    available = find(histogram < clipCount);
                    take = min(excess, numel(available));
                    histogram(available(1:take)) = ...
                        histogram(available(1:take)) + 1;
                    excess = excess - take;
                end
            end

            % Now we calculate the CDF and store it for this specific tile
            % into the tileMaps
            tileMaps(:,tr,tc) = cumsum(histogram) / pixelCount;
        end
    end

    % By this point, the CDF for each tile is calculated and now we need to
    % apply them to the image but we do so with bilinear interpolation.
    % This is done since if we were to just apply each mapping for each
    % tile, there would be visible boundaries between each tile. 
     
    % We begin bilinear interpolation by finding the 4 nearest tiles for
    % every point, the upper left, upper right, lower left, and lower
    % right. lowRow represents which lower row to use for each pixel
    % and highRow represents which upper row to use for each pixel. Once
    % that is figured out we give weights for each row depending on how
    % close they are to the current pixel being looked at.
    lowRow = ones(M,1);
    highRow = ones(M,1);
    rowWeight = zeros(M,1);
    for row = 1:M
        if row >= rowCenters(end)
            lowRow(row) = tileRows;
            highRow(row) = tileRows;
        elseif row > rowCenters(1)
            highRow(row) = find(rowCenters > row, 1, 'first');
            lowRow(row) = highRow(row)-1;
            rowWeight(row) = (row-rowCenters(lowRow(row))) / ...
                (rowCenters(highRow(row))-rowCenters(lowRow(row)));
        end
    end
    
    % Same exact algorithm as before but for the columns instead
    lowCol = ones(N,1);
    highCol = ones(N,1);
    colWeight = zeros(N,1);
    for col = 1:N
        if col >= colCenters(end)
            lowCol(col) = tileCols;
            highCol(col) = tileCols;
        elseif col > colCenters(1)
            highCol(col) = find(colCenters > col, 1, 'first');
            lowCol(col) = highCol(col)-1;
            colWeight(col) = (col-colCenters(lowCol(col))) / ...
                (colCenters(highCol(col))-colCenters(lowCol(col)));
        end
    end

    % Bilinearly interpolate the four surrounding tile mappings. We find
    % the corresponding 4 close tiles for each pixel and use these tile's
    % weights calculated previously and we average them out with their
    % respective mappings calculated intensity value and we average the 4
    % of them out. Essentially, the closer a pixel is to certain tile, the
    % more the corresponding tile's intensity it will be mapped to. 
    output = zeros(M, N);
    binImage = min(numBins, floor(V*numBins) + 1);
    for row = 1:M
        r0 = lowRow(row);
        r1 = highRow(row);
        wy = rowWeight(row);

        for col = 1:N
            c0 = lowCol(col);
            c1 = highCol(col);
            wx = colWeight(col);
            bin = binImage(row,col);

            top = (1-wx)*tileMaps(bin,r0,c0) + ...
                  wx*tileMaps(bin,r0,c1);
            bottom = (1-wx)*tileMaps(bin,r1,c0) + ...
                     wx*tileMaps(bin,r1,c1);
            output(row,col) = (1-wy)*top + wy*bottom;
        end
    end

    output = max(0, min(1, output));
end
