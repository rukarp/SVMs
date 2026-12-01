# SVMの関数をまとめた親クラス
from DSMO_gizi_base import BaseDSMO_for_Gizi

# Numpy
import numpy as np

# MPI
from mpi4py import MPI
import socket

# リストのコピー用
import copy

# グラフのプロット用
import matplotlib.pyplot as plt
#from mpl_toolkits.mplot3d import Axes3D

# 時間計測用
import time

# f1スコア計算用
from sklearn.metrics import f1_score

# 学習データ
import data_iris as ir
import data_cancer as ca
import data_adult as ad
import data_airline as ai

# excel出力用
from openpyxl import Workbook
from openpyxl import load_workbook

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
host = socket.gethostname()

#buffer_size = 32768




# 疑似データ用のクラス
class MySVM(BaseDSMO_for_Gizi):  


    def calculate_SV_RMSE(self, Y_pred_ori_no_int, Y_pred_no_int):
        # 標準偏差を計算
        std_f = np.std(Y_pred_ori_no_int)
        if std_f < 1e-16:
            std_f += 1e-12
        
        Y_pred_ori = np.where(Y_pred_ori_no_int >= 0, 1, -1)
        Y_pred = np.where(Y_pred_no_int >= 0, 1, -1)

        SA = np.mean(Y_pred_ori == Y_pred)
        
        rmse = np.sqrt(np.mean((Y_pred_ori_no_int - Y_pred_no_int) ** 2))
        nrmse = rmse / std_f
        
        mae = np.mean(np.abs(Y_pred_ori_no_int - Y_pred_no_int))
        nmae = mae / std_f

        return SA, nrmse, nmae, np.max(Y_pred_no_int), np.min(Y_pred_no_int)    
    
    def calculate_w_cos(self, w_ori, w, b_ori, b):
        
        # 拡張ベクトル (w, b)^T
        w_ori_ext = np.append(w_ori, b_ori)
        w_ext = np.append(w, b)

        # コサイン類似度
        cos_theta = np.dot(w_ori_ext, w_ext) / (np.linalg.norm(w_ori_ext) * np.linalg.norm(w_ext))

        # 丸め誤差対策
        cos_theta = np.clip(cos_theta, -1.0, 1.0)

        # 角度（ラジアン）
        theta = np.arccos(cos_theta)

        # 角度（度）
        theta_deg = np.degrees(theta)
        
        # bの誤差
        b_error = np.abs(b_ori - b)

        return cos_theta, theta, theta_deg, b_error






def main():
    
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    host = socket.gethostname()
    
    # MPIのrankとhostを表示する
    for i in range(size):
        if rank == i:
            print(f"rank={rank}, host={host}", flush=True)
        comm.Barrier()
    
    # ---------- iris ----------
    X_train, Y_train = ir.X6_1_train, ir.Y6_1_train
    X_test, Y_test = ir.X_test, ir.Y_test
    # --------------------------
    
    # --------- cancer ---------
    #X_train, Y_train = ca.X6_5_train, ca.Y6_5_train
    #X_test, Y_test = ca.X_test, ca.Y_test
    # --------------------------

    # ---------- adult ---------
    #X_train, Y_train = ad.X6_5_train, ad.Y6_5_train
    #X_test, Y_test = ad.X_test, ad.Y_test
    # --------------------------
    
    # -------- airline ---------
    #X_train, Y_train = ai.X6_5_train, ai.Y6_5_train
    #X_test, Y_test = ai.X_test, ai.Y_test
    # --------------------------
    
    # -------------------------

    # -------- カーネルおよびパラメータ設定 ---------
    kernel = 'linear'
    #kernel = 'poly'
    #kernel = 'rbf'
    #kernel = 'sigmoid'
    
    C = 1
    gamma = 1
    
    degree = 2
    coef0 = 1
    
    plt = True
    plt = False
    # -----------------------------------------
    
    # ----- ノイズの半径の範囲を指定 (最小値, 最大値) -----
    radius = (0.05, 0.1)
    radius = (0.1, 0.2)
    # --------------------------------------------------
    
    # --------------------------------------------------
    C_list = [10**(-1), 10**(-0.5), 10**0, 10**0.5, 10**1]
    r_list = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    # --------------------------------------------------

    # --- カーネルを指定してインスタンスを生成 ---
    if kernel == 'linear':
        mysvm = MySVM(kernel = 'linear', C = C)#, tol= 1e-2)
    elif kernel == 'poly':
        mysvm = MySVM(kernel = 'poly', degree = degree, coef0 = coef0, C = C)
    elif kernel == 'rbf':
        mysvm = MySVM(kernel = 'rbf', gamma = gamma, C = C)
    elif kernel == 'sigmoid':
        mysvm = MySVM(kernel = 'sigmoid', gamma = gamma, coef0 = coef0, C = C)   
    mysvm.max_iterations = 1000000
    #mysvm.tol = 1e-2
    # -----------------------------------------


    # --------------------------------------------------------
    
    #rankごとにデータを取得
    if rank < size:
        X_train = X_train[rank]
        Y_train = Y_train[rank]
    else:
        X_train, Y_train = None, None
    
    # -------------ループ用の変更点------------------------
    # excel出力用
    if rank == 0:
        sheet_names = [
            "d_move_avg",
            "Accuracy",
            "SA",
            "NRMSE",
            "cos",
            "angle",
            "b_error",
            "make_fake_data time",
            "fitting_time",
        ]
        wb = Workbook()

        # 最初のSheetを削除
        wb.remove(wb.active)

        for name in sheet_names:
            ws = wb.create_sheet(name)
            ws.cell(row=1, column=1).value = "r/C"
            # Cを書く
            for j, C in enumerate(C_list):
                ws.cell(row=1, column=j+2).value = C
            # rを書く
            for i, r in enumerate(r_list):
                ws.cell(row=i+2, column=1).value = r
        wb.save("result.xlsx")
                    
    X_train_ori, Y_train_ori = X_train, Y_train
        
    # C, r の総当たりで実験
    for C in C_list:
        mysvm.C = C
        if rank == 0:
            print(f"C: {C}", flush=True)
        X_train, Y_train = X_train_ori, Y_train_ori
    # ----------------------------------------------------
        

        # オリジナルデータのラベルの最小値と最大値を取得
        mysvm.min_val = np.min(Y_train)
        mysvm.max_val = np.max(Y_train)

        X_train_all = comm.gather(X_train, root=0)
        Y_train_all = comm.gather(Y_train, root=0)
        
        # 学習(集約，オリジナルデータ)
        if rank == 0:
            X_train_all = np.vstack(X_train_all)
            Y_train_all = np.concatenate(Y_train_all)

            print("---------- Centralized Learning ----------", flush=True)
            
            X_low_len = np.count_nonzero(Y_train_all == mysvm.min_val)
            X_up_len = np.count_nonzero(Y_train_all == mysvm.max_val)
            print(f"low: {X_low_len} samples, up: {X_up_len}samples\n", flush=True)
            
            t_start = time.time()      
            
            mysvm.fit_L(X_train_all, Y_train_all)
            
            t_end = time.time()
            print(f"\nfitting time : {t_end - t_start}\n", flush=True)
            
            Y_pred_no_int = np.array([mysvm.f(x) for x in X_test])
            Y_pred = np.where(Y_pred_no_int >= 0, 1, -1)

            accuracy = np.mean(Y_pred == Y_test)
            print(f'Accuracy: {accuracy * 100:.2f}%', flush=True)
            f1 = f1_score(Y_pred, Y_test)
            print(f'F1: {f1 * 100:.2f}%', flush=True)
                    
            print(f'[MIN, MAX]: [{np.min(Y_pred_no_int):.12f}, {np.max(Y_pred_no_int):.12f}]\n', flush=True)

        else:
            Y_pred_no_int = None
            mysvm.w = None
            mysvm.b = None
        comm.Barrier()

        Y_pred_ori_no_int = comm.bcast(Y_pred_no_int, root=0)
        w_ori = comm.bcast(mysvm.w, root=0)
        b_ori = comm.bcast(mysvm.b, root=0)

        # rのループ
        for r in r_list:
            mysvm.C = C
            radius = (r, r)
            
            if rank == 0:
                print(f"C: {C}, r: {r}", flush=True)
            X_train, Y_train = X_train_ori, Y_train_ori



            # プロット用にmy_indを設定（X_train全部がmy_ind）
            mysvm.my_ind = list(range(len(X_train)))

            if rank == 0:
                print("\n-------- Original Learning ----------", flush=True)
                t_start = time.time()
            comm.Barrier()
            # 学習(分散，SV探し用)
            mysvm.fit_L(X_train, Y_train)
            
            comm.Barrier()
            if rank == 0:
                t_end = time.time()
                print(f"\nfitting time : {t_end - t_start:.12f}\n", flush=True)
            comm.Barrier()
            
            # -----識別関数の2乗の勾配(∇(f(x))^2)を求める -----
            mysvm.grad_f = mysvm.make_gradient_f(mysvm.X, mysvm.y, mysvm.alphas, mysvm.w, mysvm.ind_sv, mysvm.ind_inner)

            mysvm.f_squared = mysvm.make_decision_func_squared(mysvm.X, mysvm.y, mysvm.alphas, mysvm.w, mysvm.b, mysvm.ind_sv, mysvm.ind_inner)
            mysvm.grad_f_squared = mysvm.make_gradient_f_squared(mysvm.f, mysvm.grad_f)
            # ----------------------------------------------
            



            
            # 疑似データを作成
            comm.Barrier()
            if rank == 0:
                start = time.time()
                
            
            d_move = r
                
            comm.Barrier()
            #X_train, Y_train = mysvm.make_fake_data(X_train, mysvm.ind_sv, lr = 0.01, max_iter=1000)
            X_train, Y_train = mysvm.make_fake_data_random(X_train, Y_train, radius = radius, max_retry = 10000)
            #X_train, Y_train = mysvm.make_fake_data_random_with_margin(X_train, Y_train, mysvm.alphas, radius = radius, max_retry = 10000)
            #X_train, Y_train, d_move = mysvm.make_fake_data_KKT(X_train, Y_train, mysvm.alphas, radius = radius, max_retry = 10000)
            #X_train, Y_train, d_move = mysvm.make_fake_data_KKT_QP(X_train, Y_train, mysvm.alphas, radius = radius, max_retry = 10000)
            comm.Barrier()
            
            d_move_sum = comm.reduce(d_move, op=MPI.SUM, root=0)
            
            if rank == 0:
                end = time.time()
                make_fake_data_time = end - start
                print(f"make_fake_data time: {make_fake_data_time}", flush=True)
                
                d_move_avg = d_move_sum / size
                print(f"Average d_move: {d_move_avg}", flush=True)
            comm.Barrier()

        
            
            
                
            
            
            if rank == 0:
                print("\n---------- Distributed Learning(Pseudo-Data)----------", flush=True)
            comm.Barrier()
            
            X_low_len = np.count_nonzero(Y_train == mysvm.min_val)
            X_up_len = np.count_nonzero(Y_train == mysvm.max_val)
            for i in range(size):
                if rank == i:
                    print(f'Agent {i} ', end="", flush=True)
                    print(f"low: {X_low_len} samples, up: {X_up_len}samples", flush=True)
                comm.Barrier()
            
            if rank == 0:
                print("", flush=True)
                t_start = time.time()
            comm.Barrier()
            
            # 学習(分散)
            mysvm.fit_D(X_train, Y_train)

            comm.Barrier()
            if rank == 0:
                t_end = time.time()
                fitting_time = t_end - t_start
                print(f"fitting time : {fitting_time}\n", flush=True)
            comm.Barrier()

            # 目的関数の値を Agent0 に集約
            mysvm.objective_value_list = comm.gather(mysvm.objective_value, root=0)
            mysvm.num_samples_list = comm.gather(mysvm.num_samples, root=0)
            
            # テスト(分散)
            Y_pred_no_int = np.array([mysvm.f(x) for x in X_test])
            Y_pred = np.where(Y_pred_no_int >= 0, 1, -1)
            accuracy = np.mean(Y_pred == Y_test)
            f1 = f1_score(Y_pred, Y_test)
            SA, nrmse, nmae, max_f, min_f = mysvm.calculate_SV_RMSE(Y_pred_ori_no_int, Y_pred_no_int)
            if mysvm.kernel == "linear":
                cos_theta, theta, theta_deg, b_error = mysvm.calculate_w_cos(w_ori, mysvm.w, b_ori, mysvm.b)

            # 目的関数値の値を再計算 -------------
            L1, L2 = 0, 0
            for i in np.concatenate((mysvm.ind_sv, mysvm.ind_inner)):
                L2 -= mysvm.alphas[i]
                for j in np.concatenate((mysvm.ind_sv, mysvm.ind_inner)):
                    L1 += mysvm.alphas[i] * mysvm.alphas[j] * mysvm.y[i] * mysvm.y[j] * mysvm._kernel(mysvm.X[i], mysvm.X[j])
            Obj = 0.5 * L1 + L2

            Obj_list = comm.gather(Obj, root=0)
            # ----------------------------------
            
            accuracy_list = comm.gather(accuracy, root=0)
            f1_list = comm.gather(f1, root=0)
            
            for i in range(size):
                if rank == i:
                    print(f'Agent {i}', flush=True)
                    print(f'SV_len: {len(mysvm.ind_sv)}', flush=True)
                    print(f'INNER_len: {len(mysvm.ind_inner)}', flush=True)
                    #print(f'w: {mysvm.w}', flush=True)
                    #print(f'b: {mysvm.b}', flush=True)
                    #print(f'alpahs: {mysvm.alphas}', flush=True)
                    #print(' ')
                    #Y_pred = mysvm.predict(X_test)
                    #print(f'Y_test: {Y_test}', flush=True)
                    #print(f'Y_predict: {Y_pred}', flush=True)
                    #accuracy = np.mean(Y_pred == Y_test)
                    print(f'Accuracy: {accuracy * 100:.2f}%', flush=True)
                    #f1 = f1_score(Y_pred, Y_test)
                    print(f'F1: {f1 * 100:.2f}%', flush=True)
                    print(f'SA: {SA* 100:.2f}%', flush=True)
                    print(f'NRMSE: {nrmse:.12f}', flush=True)
                    print(f'NMAE: {nmae:.12f}', flush=True)
                    print(f'[MIN, MAX]: [{min_f:.12f}, {max_f:.12f}]', flush=True)
                    if mysvm.kernel == "linear":
                        print(f'cos: {cos_theta:.12f}', flush=True)
                        print(f'angle: {theta_deg:.12f} deg ({theta:.12f} rad)', flush=True)
                        print(f'b_error: {b_error:.12f}', flush=True)
                    print('', flush=True)
                
                comm.Barrier()
                
            
            
            
            
            # excel出力
            if rank == 0:
                wb = load_workbook("result.xlsx")

                row = r_list.index(r) + 2
                col = C_list.index(C) + 2

                wb["d_move_avg"].cell(row=row, column=col).value = d_move_avg
                wb["Accuracy"].cell(row=row, column=col).value = accuracy
                wb["SA"].cell(row=row, column=col).value = SA
                wb["NRMSE"].cell(row=row, column=col).value = nrmse
                wb["cos"].cell(row=row, column=col).value = cos_theta
                wb["angle"].cell(row=row, column=col).value = theta_deg
                wb["b_error"].cell(row=row, column=col).value = b_error
                wb["make_fake_data time"].cell(row=row, column=col).value = make_fake_data_time
                wb["fitting_time"].cell(row=row, column=col).value = fitting_time

                wb.save("result.xlsx")
            comm.Barrier()
                
        
 

            
            

if __name__ == "__main__":
    main()