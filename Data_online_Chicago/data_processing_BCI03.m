clear all;
close all;
%% Sessions and sets
files.sessions = {...
229,...
229,...
229,...
    };

files.sets = {...
3,...
4,...
5,...
    };

%% Loop over sessions and sets
for session_idx = 1:length(files.sessions)

    [data, idata, ~ , ~] = prepData();

    %Determine Subject

    targ_pos = [(data.TaskStateMasks.target(3,1:end-1))',...
        (data.TaskStateMasks.target(2,1:end-1))'];

    kin = data.Kinematics.ActualPos(1:end-1,2:3);
    phase = data.TaskStateMasks.state_num(1:end-1);

    phase_name = data.TaskStateMasks.states;

    classifier_output = data.Kinematics.Control(1:end-1,9);
    prob_error = data.Kinematics.Control(1:end-1,10);


    %% Data saving

    save(convertCharsToStrings(append('BCI03','_',num2str(files.sessions{session_idx}),...
        '_',num2str(files.sets{session_idx}),'_','data.mat')),...
        "kin",...
        "targ_pos",...
        "phase",...
        "phase_name",...
        "classifier_output",...
        "prob_error");

end

figure;
yyaxis left
plot(sqrt((data.Kinematics.Control(data.TaskStateMasks.state_num==3,2)).^2+(data.Kinematics.Control(data.TaskStateMasks.state_num==3,3)).^2));
hold on;
yyaxis right
plot(data.Kinematics.Control(data.TaskStateMasks.state_num==3,18))
yline(0.9)