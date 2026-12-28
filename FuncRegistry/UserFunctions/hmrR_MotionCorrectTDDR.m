% SYNTAX:
% data_dod = hmrR_MotionCorrectTDDR(data_dod, mlActMan, mlActAuto, turnon)
%
% UI NAME:
% TDDR_Motion_Correction
%
% DESCRIPTION:
% Corrects motion artifacts by computing the temporal derivative of the dod
% signal, applying robust regression (Tukey's biweight) to reduce the magnitude
% of outlying fluctuations, then integrating to recover the corrected signal.
% Effective against both spike artifacts and baseline shifts, and requires no
% tuning parameters.
%
% The algorithm follows the procedure described in:
% Fishburn, F.A., Ludlum, R.S., Vaidya, C.J., & Medvedev, A.V. (2019).
% Temporal Derivative Distribution Repair (TDDR): A motion correction method
% for fNIRS. NeuroImage, 184, 171-179. doi:10.1016/j.neuroimage.2018.09.025
%
% INPUTS:
% data_dod - SNIRF data structure data, containing delta_OD data
% mlActMan - Cell array of vectors, one for each time base in data_dod, specifying
%            active/inactive channels with 1 meaning active, 0 meaning inactive.
% mlActAuto - Cell array of vectors, one for each time base in data_dod, specifying
%            active/inactive channels with 1 meaning active, 0 meaning inactive.
% turnon -   Optional argument to enable/disable this function in a processing
%            stream chain
%
% OUTPUTS:
% data_dod - SNIRF data structure containing modified delta_OD data
%            (channels that are not in the active ml remain unchanged)
%
% USAGE OPTIONS:
% TDDR_Motion_Correction:  dod = hmrR_MotionCorrectTDDR(dod, mlActMan, mlActAuto, turnon)
%
% PARAMETERS:
% turnon: 1
%
% PREREQUISITES:
% Intensity_to_Delta_OD: dod = hmrR_Intensity2OD( intensity )
%
% LOG:
% Algorithm by Frank Fishburn (fishburnf@upmc.edu) 10/03/2018
% Homer3 wrapper by Haiyan Kong, 2026-12-19
%
% ---------------------------------------------------------------------------
% TDDR is not part of the official Homer3 distribution. This file is a Homer3
% wrapper around the reference implementation published by the algorithm's
% author at https://github.com/frankfishburn/TDDR
% (toolboxes/Homer2/hmrMotionCorrectTDDR.m). The numerical core below is
% unchanged from that reference; only the data interface was adapted:
%   - operates on SNIRF DataClass objects instead of raw dod + SD
%   - sample rate derived from the data's own time vector
%   - active channels taken from mlActMan / mlActAuto instead of SD.MeasListAct
%
% Requires the Signal Processing Toolbox (butter, filtfilt).
%
% To verify the wrapper, run the same dod through the original Homer2 function
% and compare:  max(abs(dod_homer2 - dod_homer3))  should be ~0.
% ---------------------------------------------------------------------------
%
function data_dod = hmrR_MotionCorrectTDDR(data_dod, mlActMan, mlActAuto, turnon)

if ~exist('turnon','var') || isempty(turnon)
    turnon = 1;
end
if turnon == 0
    return;
end
if isempty(mlActMan)
    mlActMan = cell(length(data_dod),1);
end
if isempty(mlActAuto)
    mlActAuto = cell(length(data_dod),1);
end

for iBlk = 1:length(data_dod)

    dod      = data_dod(iBlk).GetDataTimeSeries();
    t        = data_dod(iBlk).GetTime();
    MeasList = data_dod(iBlk).GetMeasList();

    sample_rate = 1 / mean(diff(t));

    mlActMan{iBlk}  = mlAct_Initialize(mlActMan{iBlk},  MeasList);
    mlActAuto{iBlk} = mlAct_Initialize(mlActAuto{iBlk}, MeasList);
    lstAct = mlAct_CombineIndexLists( mlActMan{iBlk}, mlActAuto{iBlk}, MeasList );

    dodTDDR = dod;

    for ii = 1:length(lstAct)

        idx_ch = lstAct(ii);

        %% Preprocess: Separate high and low frequencies
        filter_cutoff = .5;
        filter_order  = 3;
        Fc = filter_cutoff * 2/sample_rate;
        if Fc < 1
            [fb,fa] = butter(filter_order,Fc);
            signal_low = filtfilt(fb,fa,dod(:,idx_ch));
        else
            signal_low = dod(:,idx_ch);
        end
        signal_high = dod(:,idx_ch) - signal_low;

        %% Initialize
        tune = 4.685;
        D    = sqrt(eps(class(dod)));
        mu   = inf;
        iter = 0;

        %% Step 1. Compute temporal derivative of the signal
        deriv = diff(signal_low);

        %% Step 2. Initialize observation weights
        w = ones(size(deriv));

        %% Step 3. Iterative estimation of robust weights
        while iter < 50

            iter = iter + 1;
            mu0  = mu;

            % Step 3a. Estimate weighted mean
            mu = sum( w .* deriv ) / sum( w );

            % Step 3b. Calculate absolute residuals of estimate
            dev = abs(deriv - mu);

            % Step 3c. Robust estimate of standard deviation of the residuals
            sigma = 1.4826 * median(dev);

            % Step 3d. Scale deviations by standard deviation and tuning parameter
            r = dev / (sigma * tune);

            % Step 3e. Calculate new weights according to Tukey's biweight function
            w = ((1 - r.^2) .* (r < 1)) .^ 2;

            % Step 3f. Terminate if new estimate is within machine-precision of old
            if abs(mu-mu0) < D*max(abs(mu),abs(mu0))
                break;
            end

        end

        %% Step 4. Apply robust weights to centered derivative
        new_deriv = w .* (deriv-mu);

        %% Step 5. Integrate corrected derivative
        signal_low_corrected = cumsum([0; new_deriv]);

        %% Postprocess: Center the corrected signal
        signal_low_corrected = signal_low_corrected - mean(signal_low_corrected);

        %% Postprocess: Merge back with uncorrected high frequency component
        dodTDDR(:,idx_ch) = signal_low_corrected + signal_high;

    end

    data_dod(iBlk).SetDataTimeSeries(dodTDDR);

end
