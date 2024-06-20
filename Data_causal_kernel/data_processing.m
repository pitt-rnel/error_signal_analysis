clear all;
close all;
%% Sessions and sets
files.sessions = {...
1809,...
1811,...
1816,...
    };

files.sets = {...
5,...
3,...
5,...
    };

%% Loop over sessions and sets
for session_idx = 1:length(files.sessions)
    [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx});

    %Determine Subject
    subject = data.XM.subject_name{1}(1:5);

    %Channel Mapping
    chan_mask_motor = ~logical(1:256);
    chan_mask_sensory = ~logical(1:256);
    switch subject
        case 'CRS07'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS02'
            chan_mask_motor([1:64,97:112,113:2:127,129:192, 225:240, 241:2:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS08'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
    end

    chan_mask_multichan = [1:5:1280];
    no_nan_mask = ~data.spike_nan_idx;

    spikeCount = data.SpikeCount(no_nan_mask, chan_mask_multichan);

    motor_spikes = spikeCount(:, chan_mask_motor)';
    sensory_spikes = spikeCount(:, chan_mask_sensory)';

    % targ_pos = [(data.TaskStateMasks.target(4,:).*cos(data.TaskStateMasks.target(2,:)))',...
    %     (data.TaskStateMasks.target(4,:).*sin(data.TaskStateMasks.target(2,:)))'];

    targ_pos = [(data.TaskStateMasks.target(3,:))',...
        (data.TaskStateMasks.target(2,:))'];

    kin = data.Kinematics.ActualPos(:,2:3);
    phase = data.TaskStateMasks.state_num;

    phase_name = data.TaskStateMasks.states;

    %% Spike filtering

    SpikeFilter = [.0636 .0615 .0594 .0574 .0555 .0536 .0518 .0501 .0484 .0467 .0452 .0436 .0422 .0408 .0394 .0381 .0368 .0355 .0343 .0331 .0321 .0310]'; %JW: new values for 50 Hz sampling
    frm = conv2(sqrt([motor_spikes]'),SpikeFilter,'valid');
    frs = conv2(sqrt([sensory_spikes]'),SpikeFilter,'valid');
    frm = [zeros(size(SpikeFilter,1)-1,size(frm,2)); frm];
    frs = [zeros(size(SpikeFilter,1)-1,size(frs,2)); frs];
    

    %% Data saving

    save(convertCharsToStrings(append(subject,'_',num2str(files.sessions{session_idx}),...
        '_',num2str(files.sets{session_idx}),'_','data.mat')),...
        "frm",...
        "frs",...
        "kin",...
        "targ_pos",...
        "phase",...
        "phase_name");




end

%%
clear all;
close all;
%% Sessions and sets
files.sessions = {...
2037,...
2037,...
2037,...
    };

files.sets = {...
4,...
5,...
9,...
    };

%% Loop over sessions and sets
for session_idx = 1:length(files.sessions)
    [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx});

    %Determine Subject
    subject = data.XM.subject_name{1}(1:5);

    %Channel Mapping
    chan_mask_motor = ~logical(1:256);
    chan_mask_sensory = ~logical(1:256);
    switch subject
        case 'CRS07'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS02'
            chan_mask_motor([1:64,97:112,113:2:127,129:192, 225:240, 241:2:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS08'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
    end

    chan_mask_multichan = [1:5:1280];
    no_nan_mask = ~data.spike_nan_idx;

    spikeCount = data.SpikeCount(no_nan_mask, chan_mask_multichan);

    motor_spikes = spikeCount(:, chan_mask_motor)';
    sensory_spikes = spikeCount(:, chan_mask_sensory)';

    targ_pos = [(data.TaskStateMasks.target(4,:).*cos(data.TaskStateMasks.target(2,:)))',...
        (data.TaskStateMasks.target(4,:).*sin(data.TaskStateMasks.target(2,:)))'];

    % targ_pos = [(data.TaskStateMasks.target(3,:))',...
    %     (data.TaskStateMasks.target(2,:))'];

    kin = data.Kinematics.ActualPos(:,2:3);
    phase = data.TaskStateMasks.state_num;

    phase_name = data.TaskStateMasks.states;

    %% Spike filtering
    SpikeFilter = [.0636 .0615 .0594 .0574 .0555 .0536 .0518 .0501 .0484 .0467 .0452 .0436 .0422 .0408 .0394 .0381 .0368 .0355 .0343 .0331 .0321 .0310]'; %JW: new values for 50 Hz sampling
    frm = conv2(sqrt([motor_spikes]'),SpikeFilter,'valid');
    frs = conv2(sqrt([sensory_spikes]'),SpikeFilter,'valid');
    frm = [zeros(size(SpikeFilter,1)-1,size(frm,2)); frm];
    frs = [zeros(size(SpikeFilter,1)-1,size(frs,2)); frs];

    %% Data saving

    save(convertCharsToStrings(append(subject,'_',num2str(files.sessions{session_idx}),...
        '_',num2str(files.sets{session_idx}),'_','data.mat')),...
        "frm",...
        "frs",...
        "kin",...
        "targ_pos",...
        "phase",...
        "phase_name");




end
%%
clear all;
close all;
%% Sessions and sets
files.sessions = {...
147,...
72,...
150,...
    };

files.sets = {...
3,...
5,...
3,...
    };

files.loc = {...
'L',...
'H',...
'L',...
    };

%% Loop over sessions and sets
for session_idx = 1:length(files.sessions)

    if files.loc{session_idx} == 'H'
        [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx},'subject','CRS07Home','class','MotorExperiments');
    elseif files.loc{session_idx} == 'L'
        [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx},'subject','CRS07Lab','class','MotorExperiments');
    end

    %Determine Subject
    subject = data.XM.subject_name{1}(1:5);

    %Channel Mapping
    chan_mask_motor = ~logical(1:256);
    chan_mask_sensory = ~logical(1:256);
    switch subject
        case 'CRS07'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS02'
            chan_mask_motor([1:64,97:112,113:2:127,129:192, 225:240, 241:2:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS08'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
    end

    chan_mask_multichan = [1:5:1280];
    no_nan_mask = ~data.spike_nan_idx;

    spikeCount = data.SpikeCount(no_nan_mask, chan_mask_multichan);

    motor_spikes = spikeCount(:, chan_mask_motor)';
    sensory_spikes = spikeCount(:, chan_mask_sensory)';

    % targ_pos = [(data.TaskStateMasks.target(4,:).*cos(data.TaskStateMasks.target(2,:)))',...
    %     (data.TaskStateMasks.target(4,:).*sin(data.TaskStateMasks.target(2,:)))'];

    targ_pos = [(data.TaskStateMasks.target(3,:))',...
        (data.TaskStateMasks.target(2,:))'];

    kin = data.Kinematics.ActualPos(:,2:3);
    phase = data.TaskStateMasks.state_num;

    phase_name = data.TaskStateMasks.states;

    %% Spike filtering
    SpikeFilter = [.0636 .0615 .0594 .0574 .0555 .0536 .0518 .0501 .0484 .0467 .0452 .0436 .0422 .0408 .0394 .0381 .0368 .0355 .0343 .0331 .0321 .0310]'; %JW: new values for 50 Hz sampling
    frm = conv2(sqrt([motor_spikes]'),SpikeFilter,'valid');
    frs = conv2(sqrt([sensory_spikes]'),SpikeFilter,'valid');
    frm = [zeros(size(SpikeFilter,1)-1,size(frm,2)); frm];
    frs = [zeros(size(SpikeFilter,1)-1,size(frs,2)); frs];

    %% Data saving

    save(convertCharsToStrings(append(subject,'_',num2str(files.sessions{session_idx}),files.loc{session_idx},...
        '_',num2str(files.sets{session_idx}),'_','data.mat')),...
        "frm",...
        "frs",...
        "kin",...
        "targ_pos",...
        "phase",...
        "phase_name");




end
%%
clear all;
close all;
%% Sessions and sets
files.sessions = {...
154,...
154,...
154,...
    };

files.sets = {...
6,...
12,...
13,...
    };

files.loc = {...
'H',...
'H',...
'H',...
    };

%% Loop over sessions and sets
for session_idx = 1:length(files.sessions)

    if files.loc{session_idx} == 'H'
        [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx},'subject','CRS07Home','class','MotorExperiments');
    elseif files.loc{session_idx} == 'L'
        [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx},'subject','CRS07Lab','class','MotorExperiments');
    end

    %Determine Subject
    subject = data.XM.subject_name{1}(1:5);

    %Channel Mapping
    chan_mask_motor = ~logical(1:256);
    chan_mask_sensory = ~logical(1:256);
    switch subject
        case 'CRS07'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS02'
            chan_mask_motor([1:64,97:112,113:2:127,129:192, 225:240, 241:2:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS08'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
    end

    chan_mask_multichan = [1:5:1280];
    no_nan_mask = ~data.spike_nan_idx;

    spikeCount = data.SpikeCount(no_nan_mask, chan_mask_multichan);

    motor_spikes = spikeCount(:, chan_mask_motor)';
    sensory_spikes = spikeCount(:, chan_mask_sensory)';

    targ_pos = [(data.TaskStateMasks.target(4,:).*cos(data.TaskStateMasks.target(2,:)))',...
        (data.TaskStateMasks.target(4,:).*sin(data.TaskStateMasks.target(2,:)))'];

    % targ_pos = [(data.TaskStateMasks.target(3,:))',...
    %     (data.TaskStateMasks.target(2,:))'];

    kin = data.Kinematics.ActualPos(:,2:3);
    phase = data.TaskStateMasks.state_num;

    phase_name = data.TaskStateMasks.states;

    %% Spike filtering
    SpikeFilter = [.0636 .0615 .0594 .0574 .0555 .0536 .0518 .0501 .0484 .0467 .0452 .0436 .0422 .0408 .0394 .0381 .0368 .0355 .0343 .0331 .0321 .0310]'; %JW: new values for 50 Hz sampling
    frm = conv2(sqrt([motor_spikes]'),SpikeFilter,'valid');
    frs = conv2(sqrt([sensory_spikes]'),SpikeFilter,'valid');
    frm = [zeros(size(SpikeFilter,1)-1,size(frm,2)); frm];
    frs = [zeros(size(SpikeFilter,1)-1,size(frs,2)); frs];

    %% Data saving

    save(convertCharsToStrings(append(subject,'_',num2str(files.sessions{session_idx}),files.loc{session_idx},...
        '_',num2str(files.sets{session_idx}),'_','data.mat')),...
        "frm",...
        "frs",...
        "kin",...
        "targ_pos",...
        "phase",...
        "phase_name");




end
%%
clear all;
close all;
%% Sessions and sets
files.sessions = {...
8,...
3,...
6,...
    };

files.sets = {...
4,...
9,...
3,...
    };

files.loc = {...
'L',...
'H',...
'H',...
    };

%% Loop over sessions and sets
for session_idx = 1:length(files.sessions)

    if files.loc{session_idx} == 'H'
        [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx},'subject','CRS08Home','class','MotorExperiments');
    elseif files.loc{session_idx} == 'L'
        [data, idata] = loadData(files.sessions{session_idx}, files.sets{session_idx},'subject','CRS08Lab','class','MotorExperiments');
    end

    %Determine Subject
    subject = data.XM.subject_name{1}(1:5);

    %Channel Mapping
    chan_mask_motor = ~logical(1:256);
    chan_mask_sensory = ~logical(1:256);
    switch subject
        case 'CRS07'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS02'
            chan_mask_motor([1:64,97:112,113:2:127,129:192, 225:240, 241:2:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
        case 'CRS08'
            chan_mask_motor([1:64,97:128, 129:192, 225:256]) = true;
            chan_mask_sensory([65:96, 193:224]) = true;
    end

    chan_mask_multichan = [1:5:1280];
    no_nan_mask = ~data.spike_nan_idx;

    spikeCount = data.SpikeCount(no_nan_mask, chan_mask_multichan);

    motor_spikes = spikeCount(:, chan_mask_motor)';
    sensory_spikes = spikeCount(:, chan_mask_sensory)';

    % targ_pos = [(data.TaskStateMasks.target(4,:).*cos(data.TaskStateMasks.target(2,:)))',...
    %     (data.TaskStateMasks.target(4,:).*sin(data.TaskStateMasks.target(2,:)))'];

    targ_pos = [(data.TaskStateMasks.target(3,:))',...
        (data.TaskStateMasks.target(2,:))'];

    kin = data.Kinematics.ActualPos(:,2:3);
    phase = data.TaskStateMasks.state_num;

    phase_name = data.TaskStateMasks.states;

    %% Spike filtering
    SpikeFilter = [.0636 .0615 .0594 .0574 .0555 .0536 .0518 .0501 .0484 .0467 .0452 .0436 .0422 .0408 .0394 .0381 .0368 .0355 .0343 .0331 .0321 .0310]'; %JW: new values for 50 Hz sampling
    frm = conv2(sqrt([motor_spikes]'),SpikeFilter,'valid');
    frs = conv2(sqrt([sensory_spikes]'),SpikeFilter,'valid');
    frm = [zeros(size(SpikeFilter,1)-1,size(frm,2)); frm];
    frs = [zeros(size(SpikeFilter,1)-1,size(frs,2)); frs];

    %% Data saving

    save(convertCharsToStrings(append(subject,'_',num2str(files.sessions{session_idx}),files.loc{session_idx},...
        '_',num2str(files.sets{session_idx}),'_','data.mat')),...
        "frm",...
        "frs",...
        "kin",...
        "targ_pos",...
        "phase",...
        "phase_name");




end