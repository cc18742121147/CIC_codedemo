clc;
clear;
jjj=0;

% ========== 1. Load data ==========
load('MSRCV1_Per0.9.mat')

X = data;
num_view = length(X);

total_samples = size(data{1}, 2);
ind_folds = ones(total_samples, num_view);
truthF = truelabel{1};
numClust = length(unique(truthF));

% ========== 2. Construct missing sample indicator matrix ind_folds ==========
for iv = 1:num_view
    for i = 1:total_samples
        if all(isnan(data{iv}(:, i)))  
            ind_folds(i, iv) = 0;
        end
    end
end

    k_idx = cell(num_view, 1);  
    m_idx = cell(num_view, 1);   
    n_known = zeros(num_view, 1);  
    n_missing = zeros(num_view, 1);

for iv = 1:num_view
        k_idx{iv} = find(ind_folds(:,iv) ~= 0);
        m_idx{iv} = find(ind_folds(:,iv) == 0);
        n_known(iv) = length(k_idx{iv}); 
        n_missing(iv) = length(m_idx{iv});

end

lambda1=[1 1 1 1 1 1];     
lambda2 = 0.0001;
lambda3 = 0.0001;
      

lamc= [0.7 0.1 1.9 8 6 4];
lama = 1;

INI_1=[15 53 76 101 140 154 192];

for iv=1:num_view
    viewINI{iv}=INI_1;
end
X=normalize_data(X);
YYY=zeros(total_samples, numClust);
for asd=1:num_view    
    X1 = X{asd}';       
    X1 = double(X1);  
    X1(m_idx{asd},:) = [];
    XX{asd} = X1';       
    [Z_ini{asd}, tempF_ini{asd}] = vchuzhia(XX{asd},lama,lamc(asd),numClust);
    F_ini{asd}=unif(tempF_ini{asd},viewINI{asd},numClust);
    FFF{asd}=zeros(total_samples, numClust);
    FFF{asd}(k_idx{asd},:)=F_ini{asd};
    YYY=YYY+(1/lambda1(asd))*FFF{asd};
end

 option.Z_ini=Z_ini;
 option.F_ini=F_ini;
 option.GF=unif(YYY,INI_1,numClust);

 jjj = jjj + 1;
 t_start = tic;

 [preY_1,iter] = CIC(XX,ind_folds,lambda1,lambda2,lambda3,option);

 MAXiter=1000;

 kmeans_avg_iter = 10;  
 ACC = zeros(kmeans_avg_iter, 1);
 NMI = zeros(kmeans_avg_iter, 1);
 purity = zeros(kmeans_avg_iter, 1);
 F_all = zeros(kmeans_avg_iter, 1);
 P_all = zeros(kmeans_avg_iter, 1);
 R_all = zeros(kmeans_avg_iter, 1);
 ARi_all = zeros(kmeans_avg_iter, 1);
 RIi_all = zeros(kmeans_avg_iter, 1);
 for i=1: kmeans_avg_iter
       preY = kmeans(preY_1, numClust,'EmptyAction','singleton');
       result = ClusteringMeasure(truthF, preY);
       [ARi,RIi,MIi,HIi]=RandIndex(truthF,preY);
       [F,P,R] = compute_f(truthF,preY);
       ACC(i)     = result(1);     % ACC
       NMI(i)     = result(2);     % NMI
       purity(i)  = result(3);     % Purity
       F_all(i)   = F;             % F-measure
       P_all(i)   = P;             % Precision
       R_all(i)   = R;             % Recall
       ARi_all(i) = ARi;           % ARI
       RIi_all(i) = RIi;           % RII
 end
 ACC_fin    = mean(ACC);           % Average ACC
 NMI_fin    = mean(NMI);           % Average NMI
 purity_fin = mean(purity);        % Average Purity
 F_fin      = mean(F_all);         % AverageF-measure
 P_fin      = mean(P_all);         % AveragePrecision
 R_fin      = mean(R_all);         % AverageRecall
 ARi_fin    = mean(ARi_all);       % AverageARI
 RIi_fin    = mean(RIi_all);       % Average RII

 total_time = toc(t_start);

 measure(1,jjj) =ACC_fin;
 measure(2,jjj) =NMI_fin;
 measure(3,jjj) =purity_fin;
 measure(4,jjj) =ARi_fin;
 measure(5,jjj) =RIi_fin;  
 measure(6,jjj) =F_fin;
 measure(7,jjj) =P_fin;
 measure(8,jjj) =R_fin;
 measure(9,jjj) =lambda2;
 measure(10,jjj)=lambda3; 
 measure(11,jjj)=iter;
 measure(12,jjj)=total_time;
 save('20251208.mat','measure')


