%%  闲鱼：深度学习与智能算法
%%  所有程序清单：https://docs.qq.com/sheet/DT1hWRkpoVVJ3TGZv?tab=BB08J2
%%  微信公众号：强盛机器学习，关注公众号获得更多免费代码！
clear
clc
close all

%%  参数设置
SearchAgents = 30;                                  % population members 
Max_iterations = 500;                               % maximum number of iteration
number = 'F12';                                     % 选定优化函数，自行替换:F1~F23
[lb,ub,dim,fobj] = Get_Functions_details(number);   % [lb,ub,D,y]：下界、上界、维度、目标函数表达式

%%  调用算法
[APO_score,APO_pos,APO_curve]=APO(SearchAgents,Max_iterations,lb,ub,dim,fobj);  % 调用APO算法 北极海鹦优化算法
[BHO_score,BHO_pos,BHO_curve]=BHO(SearchAgents,Max_iterations,lb,ub,dim,fobj);  % 调用BHO算法 赏金猎人优化算法

%% Figure
figure1 = figure('Color',[1 1 1]);
G1=subplot(1,2,1,'Parent',figure1);
func_plot(number)
title(number)
xlabel('x')
ylabel('y')
zlabel('z')
subplot(1,2,2)
G2=subplot(1,2,2,'Parent',figure1);
semilogy(APO_curve,'b-','linewidth',1.5);
hold on
semilogy(BHO_curve,'r-','linewidth',1.5);
grid on;
title('收敛曲线')
xlabel('迭代次数');
ylabel('适应度值');
box on
legend('APO','BHO')
set (gcf,'position', [300,300,800,330])

