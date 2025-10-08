"""
Упрощённый прототип TM-align с синтетическими тестами
"""

import sys  
import math  
import numpy as np 
from scipy.spatial import distance  
from scipy.linalg import svd      
import random
import os

"""
Сохранить массив координат (CA-only) в PDB-файл для просмотра в PyMOL.

coords: ndarray (N,3) - координаты Calpha
path: строка - путь сохранения
chain_id: однобуквенный идентификатор цепи для PDB
start_res: номер начального остатка (по-умолчанию 1)
resnames: список трехбуквенных имен reside (len == N) или None -> все ALA
"""
def write_pdb_ca(coords, path, chain_id='A', start_res=1, resnames=None):
    #Открываем файл на запись (перезапишем, если есть)
    with open(path, 'w') as f:
        #Для каждого Calpha записываем строку ATOM с фиксированными полями:
        #Если передан список resnames - используем соответствующее имя, иначе "ALA".
        for i, c in enumerate(coords, start=start_res):
            #i - индекс остатка, c - трёхмерный вектор координат
            #определяем имя резидю
            idx = i - start_res
            if resnames is not None and 0 <= idx < len(resnames):
                resname = resnames[idx]
            else:
                resname = "ALA"
            #формируем строку PDB, подставляя resname
            f.write("ATOM  {:5d}  CA  {:3s} {}{:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00           C\n".format(
                i, resname, chain_id, i, c[0], c[1], c[2]
            ))
        #Завершающая строка PDB
        f.write("END\n")

'''
Нормировочная функция d0(L) из статьи TM-score (с защитой для коротких L).
Используется в формуле вклада пары в TM-score:
    S(i,j) = 1 / (1 + (d_ij / d0)^2)
'''
def d0_factor(L_ref):

    #Для очень коротких цепей используем фиксированную маленькую константу 0.5 A
    if L_ref <= 21:
        return 0.5
    #Для остальных - эмпирическая формула из статьи
    return 1.24 * (L_ref - 15) ** (1.0/3.0) - 1.8

'''
Взвешенная реализация алгоритма Kabsch. Находит ортогональную матрицу вращения R и вектор трансляции t, минимизирующие RMSD между P и Q @ R + t.

P, Q: numpy массивы формы (N,3) соответствующих пар точек.
weights: опциональный массив (N,) неотрицательных весов.
Возвращает R (3x3) и t (3,).
'''
def kabsch(P, Q, weights=None):
    #Если пустой вход - вернуть единичную трансформацию
    if len(P) == 0:
        return np.eye(3), np.zeros(3)

    #Если веса не заданы - используем равные веса
    if weights is None:
        weights = np.ones(len(P))

    #Сумма весов
    W = np.sum(weights)
    #Защита: если все веса нулевые — вернуть равновесные веса
    if W == 0:
        weights = np.ones(len(P))
        W = len(P)

    #Вычисляем взвешенные центры (центроиды) P и Q
    P_cent = np.sum(P * weights[:, None], axis=0) / W
    Q_cent = np.sum(Q * weights[:, None], axis=0) / W

    #Центрируем точки относительно центроидов
    Pc = P - P_cent
    Qc = Q - Q_cent

    #Вычисляем ковариационную матрицу H = Qc^T * (weights*Pc) (взвешенная)
    H = (Qc * weights[:, None]).T @ Pc

    #SVD разложение H = U S Vt
    U, S, Vt = svd(H)

    #Матрица вращения R = U * Vt
    R = U @ Vt

    #Защита от отражения: если det(R) < 0 - корректируем знак последнего столбца Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt

    #Трансляция t, чтобы Q_cent@R + t = P_cent
    t = P_cent - Q_cent @ R

    #Возвращаем найденную трансформацию
    return R, t

'''
Применить вращение R и трансляцию t к массиву координат coords (N,3). Возвращает новый массив coords @ R + t.
'''
def apply_transform(coords, R, t):
    #Защита от пустого входа
    if coords is None or len(coords) == 0:
        return np.empty((0, 3))
    #Матрично умножаем и прибавляем трансляцию
    return coords @ R + t


def rotate_coords(coords, angle_deg, axis='z'):
    theta = math.radians(angle_deg)

    #Создаём матрицу вращения вокруг выбранной оси
    if axis == 'z':
        R = np.array([[math.cos(theta), -math.sin(theta), 0],
                      [math.sin(theta),  math.cos(theta), 0],
                      [0, 0, 1]])
    elif axis == 'x':
        R = np.array([[1, 0, 0],
                      [0, math.cos(theta), -math.sin(theta)],
                      [0, math.sin(theta),  math.cos(theta)]])
    else: 
        R = np.array([[math.cos(theta), 0, math.sin(theta)],
                      [0, 1, 0],
                      [-math.sin(theta), 0, math.cos(theta)]])

    #Центроид точек (центр вращения)
    centroid = np.mean(coords, axis=0) if len(coords) > 0 else np.zeros(3)

    #Центрируем, вращаем и возвращаем обратно
    centered = coords - centroid
    rotated = centered @ R
    return rotated + centroid
#Утилиты ввода/вывода и геометри =========================================================

#Методы выравнивания (ядро алгоритма)===============================================
'''
Простейшая эвристика для присвоения вторичной структуры на основе расстояния d(i,i+2).
Возвращает список символов 'H','E','C' длины len(coords)
'''
def ca_based_ss(coords):
    n = len(coords) #Длина тракта Calpha
    ss = ['C'] * n  #по умолчанию: coil (C)
    if n < 3: #Если слишком коротко - ничего не вычисляем
        return ss
    # итерация по позициям, назначаем SS позиции i+1 используя d(i, i+2)
    for i in range(n - 2):
        d2 = np.linalg.norm(coords[i] - coords[i + 2])  # расстояние между i и i+2
        #Пороговые эвристики (простейший аналог DSSP)
        if d2 < 5.5:
            ss[i + 1] = 'H' #вероятная спираль
        elif d2 > 7.5:
            ss[i + 1] = 'E' #вероятный бета-лист
        else:
            ss[i + 1] = 'C' #coil/неопределено
    return ss

'''
Needleman-Wunsch DP по последовательностям вторичных структур.
- ss1, ss2: списки символов 'H','E','C'
- gap_open: штраф за gap (insert/delete)
Возвращает два aligned-index-list inds1, inds2 где -1 означает gap.
'''
def ss_dp_align(ss1, ss2, gap_open=-1.0):

    n, m = len(ss1), len(ss2) #длины двух SS-последовательностей
    dp = np.full((n + 1, m + 1), -np.inf)  #инициализация таблицы DP значением -inf
    dp[0, 0] = 0.0 #начальное состояние
    #Инициализация первой колонки (вставки в ss2)
    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_open
    #Инициализация первой строки (вставки в ss1)
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + gap_open
    #Основное заполнение таблицы
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            #Оценка соответствия: +1 если SS совпадают, иначе 0 (простая модель)
            match = dp[i - 1, j - 1] + (1.0 if ss1[i - 1] == ss2[j - 1] else 0.0)
            delete = dp[i - 1, j] + gap_open
            insert = dp[i, j - 1] + gap_open
            dp[i, j] = max(match, delete, insert)
    #Обратный проход (восстановление выравнивания)
    i, j = n, m
    inds1, inds2 = [], []
    tol = 1e-6
    #В цикле сравниваем значения dp, чтобы понять, откуда пришли
    while i > 0 or j > 0:
        #Предпочтение диагонали - если это match/mismatch
        if i > 0 and j > 0 and abs(dp[i, j] - (dp[i - 1, j - 1] + (1.0 if ss1[i - 1] == ss2[j - 1] else 0.0))) < tol:
            inds1.append(i - 1); inds2.append(j - 1)
            i -= 1; j -= 1
        #Иначе если пришли сверху - это deletion в ss2 (gap в ss2)
        elif i > 0 and abs(dp[i, j] - (dp[i - 1, j] + gap_open)) < tol:
            inds1.append(i - 1); inds2.append(-1)
            i -= 1
        #Иначе вставка (gap в ss1)
        else:
            inds1.append(-1); inds2.append(j - 1)
            j -= 1
    #Индексы были собраны в обратном порядке - переворачиваем
    inds1.reverse(); inds2.reverse()
    return inds1, inds2

'''
Needleman-Wunsch DP по матрице похожести S (float matrix n x m).
Здесь S[i,j] - вклад совпадения позиции i в P и позиции j в Q (обычно 1/(1+(d/d0)^2)).
gap_open - штраф за разрыв, в TM-align рекомендовано примерно -0.6.
Возвращает inds1, inds2 и итоговый dp-скор (dp[n,m]).
'''
def dp_align_similarity(S, gap_open=-0.6):

    n, m = S.shape #размеры матрицы похожести
    dp = np.full((n + 1, m + 1), -np.inf) #DP-таблица
    dp[0, 0] = 0.0
    # инициализация краёв
    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_open
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + gap_open
    #Основная формула DP: максимизируем между match (с весом S), delete, insert
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = dp[i - 1, j - 1] + S[i - 1, j - 1]
            delete = dp[i - 1, j] + gap_open
            insert = dp[i, j - 1] + gap_open
            dp[i, j] = max(match, delete, insert)
    #Обратный проход, аналогично ss_dp_align
    i, j = n, m
    inds1, inds2 = [], []
    tol = 1e-6
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(dp[i, j] - (dp[i - 1, j - 1] + S[i - 1, j - 1])) < tol:
            inds1.append(i - 1); inds2.append(j - 1); i -= 1; j -= 1
        elif i > 0 and abs(dp[i, j] - (dp[i - 1, j] + gap_open)) < tol:
            inds1.append(i - 1); inds2.append(-1); i -= 1
        else:
            inds1.append(-1); inds2.append(j - 1); j -= 1
    inds1.reverse(); inds2.reverse()
    return inds1, inds2, dp[n, m]

''' 
Преобразовать aligned-index-list inds1, inds2 (с -1 в позиции gaps) в список реальных пар (i,j) только для совпадающих позиций.
'''
def pairs_from_inds(inds1, inds2):

    pairs = []
    for a, b in zip(inds1, inds2):
        if a != -1 and b != -1:
            pairs.append((a, b))
    return pairs

'''
Gapless threading: генерируем seed, сдвигая короткую цепь вдоль длинной, для каждого offset делаем Kabsch и считаем TM-like скор; возвращаем лучший набор пар.
'''
def gapless_threading_seed(P, Q):
    if len(P) == 0 or len(Q) == 0:
        return []

    swapped = False
    #Обозначаем A как короткую, B как длинную (чтобы сдвигать A по B)
    if len(P) <= len(Q):
        A, B = P, Q
    else:
        A, B = Q, P
        swapped = True

    LA, LB = len(A), len(B)
    best_score = -np.inf
    best_pairs = []
    Lmax = max(len(P), len(Q)) #Нормировочный знаменатель (консервативный выбор)

    #Пробуем все возможные плацировки короткой цепи на длинной
    for offset in range(LB - LA + 1):
        Bslice = B[offset: offset + LA]  #берём сегмент длины LA
        R, t = kabsch(A, Bslice) #находим оптимальную суперпозицию сегмента
        B_al = apply_transform(Bslice, R, t) #применяем трансформацию к сегменту
        d = np.linalg.norm(A - B_al, axis=1) #расстояния по всем парам
        d0 = d0_factor(min(len(P), len(Q)))  #d0 по минимальной длине
        if d0 == 0:
            d0 = 0.5
        #TM-like score: сумма вкладов 1/(1+(d/d0)^2), нормированная на Lmax
        score = np.sum(1.0 / (1.0 + (d / d0) ** 2)) / Lmax
        #Обновляем лучший offset
        if score > best_score:
            best_score = score
            if not swapped:
                #Индексы в исходных P и Q (P - короткая/длинная в зависимости от swapped)
                best_pairs = [(i, offset + i) for i in range(LA)]
            else:
                #Если P и Q были поменяны местами - инвертируем индексы
                best_pairs = [(offset + i, i) for i in range(LA)]
    return best_pairs

'''
Посчитать TM-подобный скор и RMSD по списку пар:
    - берём пары, делаем финальную Kabsch по этим парам (для точных d_i),
    - считаем d_i и суммируем 1/(1+(d_i/d0)^2)
    - нормируем по denom (по умолчанию max(len(P),len(Q_trans)))
Возвращает (tm, rmsd).
'''
def tm_score_from_pairs(P, Q_trans, pairs, normalize='max'):
    if len(pairs) == 0:
        return -np.inf, np.nan

    #Матрицы соответствующих координат
    P_mat = np.array([P[i] for (i, j) in pairs])
    Q_mat = np.array([Q_trans[j] for (i, j) in pairs])

    #Делаем Kabsch для аккуратного выравнивания Q_mat на P_mat
    R, t = kabsch(P_mat, Q_mat)
    Q_al = apply_transform(Q_mat, R, t)

    #Расстояния по парам после выравнивания
    dists = np.linalg.norm(P_mat - Q_al, axis=1)

    #d0 как обычно
    d0 = d0_factor(min(len(P), len(Q_trans)))
    if d0 == 0:
        d0 = 0.5

    #Denom: по умолчанию нормировка по max(len(P), len(Q_trans))
    denom = max(len(P), len(Q_trans)) if normalize == 'max' else min(len(P), len(Q_trans))

    #TM-like: сумма вкладов / denom
    tm = np.sum(1.0 / (1.0 + (dists / d0) ** 2)) / denom

    #RMSD по парам
    rmsd = np.sqrt(np.mean(dists ** 2))
    return tm, rmsd

def tm_score_normalized_for_ref(P, Q_trans, pairs, L_ref):
    if len(pairs) == 0:
        return -np.inf, np.nan
    P_mat = np.array([P[i] for (i,j) in pairs])
    Q_mat = np.array([Q_trans[j] for (i,j) in pairs])
    R, t = kabsch(P_mat, Q_mat)
    Q_al = apply_transform(Q_mat, R, t)
    dists = np.linalg.norm(P_mat - Q_al, axis=1)
    d0 = d0_factor(L_ref)
    if d0 == 0:
        d0 = 0.5
    tm = np.sum(1.0 / (1.0 + (dists / d0)**2)) / float(L_ref)
    rmsd = np.sqrt(np.mean(dists**2))
    return tm, rmsd

def tm_score_both_directions(P, Q_trans, pairs):
    if len(pairs) == 0:
        return -np.inf, -np.inf, np.nan
    tm_Pref, rmsd = tm_score_normalized_for_ref(P, Q_trans, pairs, L_ref=len(P))
    tm_Qref, _    = tm_score_normalized_for_ref(P, Q_trans, pairs, L_ref=len(Q_trans))
    return tm_Pref, tm_Qref, rmsd

def combined_seed(P, Q, alpha=0.5):
    if len(P)==0 or len(Q)==0:
        return []
    ssP = ca_based_ss(P)
    ssQ = ca_based_ss(Q)
    n, m = len(P), len(Q)
    SSm = np.zeros((n,m))
    for i in range(n):
        for j in range(m):
            SSm[i,j] = 1.0 if ssP[i]==ssQ[j] else 0.0
    d0 = d0_factor(min(n,m))
    if d0 == 0:
        d0 = 0.5
    D = distance.cdist(P, Q, 'euclidean')
    Sdist = 1.0 / (1.0 + (D / d0)**2)
    S_comb = alpha * (SSm) + (1.0 - alpha) * (Sdist)
    inds1, inds2, _ = dp_align_similarity(S_comb, gap_open=-0.8)
    return pairs_from_inds(inds1, inds2)

'''
Эвристический итеративный цикл (ядро TM-align):
    - на каждой итерации:
        * строим взвешенную Kabsch-ротацию (веса w = 1/(1+(d/d0)^2))
        * применяем трансформацию ко всей Q
        * строим матрицу расстояний D и матрицу похожести S = 1/(1+(D/d0)^2)
        * запускаем DP на S с gap_open (-0.6)
    - повторяем до сходимости или max_iter
Возвращает: final pairs, final tm, final rmsd, Q_transformed, history (лог).
'''
def heuristic_iter(P, Q, init_pairs, max_iter=10, gap_open=-0.6, verbose=False):

    # защита на пустые входы
    if len(P) == 0 or len(Q) == 0:
        return [], -np.inf, np.nan, Q.copy(), []

    #Копируем seed-пары (чтобы не менять входной список)
    pairs = list(init_pairs) if init_pairs else []
    Q_trans = Q.copy() #Текущая трансформированная Q (изначально - без трансформации)
    prev_pairs = None #Для проверки сходимости
    history = [] #Лог итераций: (iter, tm, rmsd, num_pairs)

    #Итерационный цикл
    for it in range(1, max_iter + 1):
        #Если нет пар — генерируем seed с помощью gapless threading
        if len(pairs) == 0:
            pairs = gapless_threading_seed(P, Q)
            if len(pairs) == 0:
                break

        #Извлекаем соответствующие точки для текущих пар
        P_mat = np.array([P[i] for (i, j) in pairs])
        Q_mat = np.array([Q[j] for (i, j) in pairs])

        #Текущие расстояния между сопоставленными точками
        d_curr = np.linalg.norm(P_mat - Q_mat, axis=1)

        #d0 для текущей пары цепей
        d0 = d0_factor(min(len(P), len(Q)))
        if d0 == 0:
            d0 = 0.5

        #Веса для взвешенного Kabsch: пары с маленьким d_curr сильнее влияют
        weights = 1.0 / (1.0 + (d_curr / d0) ** 2)

        #Находим R,t по взвешенному Kabsch
        R, t = kabsch(P_mat, Q_mat, weights=weights)

        #Применяем трансформацию ко всей Q
        Q_trans = apply_transform(Q, R, t)

        #Полная матрица попарных расстояний между P и Q_trans
        D = distance.cdist(P, Q_trans, 'euclidean')

        #Матрица похожести S по формуле TM-align
        S = 1.0 / (1.0 + (D / d0) ** 2)

        #DP на S -> новое выравнивание
        inds1, inds2, dp_score = dp_align_similarity(S, gap_open=gap_open)

        #Преобразуем aligned-indices в список пар (i,j)
        new_pairs = pairs_from_inds(inds1, inds2)

        #Вычисляем текущий tm и rmsd (для логирования)
        tm_now, rmsd_now = tm_score_from_pairs(P, Q_trans, new_pairs)
        history.append((it, tm_now, rmsd_now, len(new_pairs)))

        #Печатаем прогресс, если verbose=True
        if verbose:
            print(f" Итерация {it}: пары {len(new_pairs)}, TM {tm_now:.6f}, RMSD {rmsd_now:.4f}")

        #Проверка на сходимость: если выравнивание не меняется - останавливаемся
        if new_pairs == pairs or new_pairs == prev_pairs:
            pairs = new_pairs
            break

        #Обновляем prev_pairs и pairs для следующей итерации
        prev_pairs = pairs
        pairs = new_pairs

    #После цикла - вычисляем итоговую оценку tm и rmsd по финальным парам и Q_trans
    tm_final, rmsd_final = tm_score_from_pairs(P, Q_trans, pairs)
    return pairs, tm_final, rmsd_final, Q_trans, history

'''
Ввозвращает две читаемые строки индексов/пробелов, полезно для отладки.
'''
def alignment_to_strings(inds1, inds2, len1, len2):
 
    s1_parts = []
    s2_parts = []
    for a, b in zip(inds1, inds2):
        s1_parts.append(f"{a:>3}" if a != -1 else "  -")
        s2_parts.append(f"{b:>3}" if b != -1 else "  -")
    s1 = ' '.join(s1_parts)
    s2 = ' '.join(s2_parts)
    return s1, s2

'''
Печать списка пар (индекс i, индекс j, расстояние, маркер соответствия).
mark '|' если distance <= thr, иначе '.'.
Также печатаем итоговое RMSD и TM-like по этим парам.
'''
def print_alignment_pairs(P, Q, pairs, thr=5.0, show_top=200):

    if len(pairs) == 0:
        print(" Нет сопоставленных пар.")
        return

    #Заголовок таблицы
    print("  i   j    dist(A)  mark")

    #Печатаем до show_top пар
    for idx, (i, j) in enumerate(pairs):
        if idx >= show_top:
            break
        d = np.linalg.norm(P[i] - Q[j]) #Расстояние между парой точек
        mark = '|' if d <= thr else '.'
        print(f"{i:4d} {j:4d}   {d:7.3f}   {mark}")

    #Вычисляем массив расстояний и итоговые метрики
    dists = np.array([np.linalg.norm(P[i] - Q[j]) for (i, j) in pairs])
    rmsd = np.sqrt(np.mean(dists ** 2)) if len(dists) > 0 else np.nan
    d0 = d0_factor(min(len(P), len(Q)))
    if d0 == 0:
        d0 = 0.5
    tm = np.sum(1.0 / (1.0 + (dists / d0) ** 2)) / max(len(P), len(Q)) if len(dists) > 0 else -np.inf
    print(f" Совпадений: {len(pairs)}; RMSD: {rmsd} A; TM-like: {tm}")
#Методы выравнивания (ядро алгоритма)===============================================

#Генераторы синтетических молекул (для тестов)===================================================
'''
Генератор приближённой alpha-спирали (Calpha trace).
Параметры:
    n - количество остатков
    radius - радиус спирали
    pitch - подъем по z на один полный виток
    residues_per_turn - количество остатков на виток
    noise - амплитуда случайного смещения координат
'''
def generate_helix(n, radius=2.3, pitch=1.5, residues_per_turn=3.6, noise=0.0):
    coords = []
    for i in range(n):
        angle = 2.0 * math.pi * (i / residues_per_turn)  
        z = pitch * i / residues_per_turn               
        x = radius * math.cos(angle)                    
        y = radius * math.sin(angle)                    
        #Добавляем небольшой случайный шум (если noise > 0)
        coords.append([x + random.uniform(-noise, noise),
                       y + random.uniform(-noise, noise),
                       z + random.uniform(-noise, noise)])
    return np.array(coords)

'''
Генератор приближённой бета-цепочки (простейший зигзаг/оси).
Параметры простые: n - количество, length задаёт шаг по x.
'''
def generate_strand(n, length=3.5, offset=0.0, noise=0.0):

    coords = []
    for i in range(n):
        x = i * (length / 2.0) #шаг по x
        y = ((-1) ** i) * 1.2 + offset #небольшой чередующийся offset по y
        z = random.uniform(-noise, noise) #случайный шум по z
        coords.append([x, y, z])
    return np.array(coords)

'''
Вставить случайные остатки (имитация вставок в последовательности).
Позиции и смещения случайны, вставки добавляются в список.
'''
def add_random_insertions(coords, num_insert=3, max_shift=3.0):

    out = coords.tolist()
    for _ in range(num_insert):
        pos = random.randint(0, max(0, len(out)))  # случайная позиция вставки
        if len(out) == 0:
            pt = [random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)]
        else:
            anchor = out[pos - 1] if pos > 0 else out[0]
            pt = [anchor[0] + random.uniform(-max_shift, max_shift),
                  anchor[1] + random.uniform(-max_shift, max_shift),
                  anchor[2] + random.uniform(-max_shift, max_shift)]
        out.insert(pos, pt)
    return np.array(out)

'''
Генерация шума
'''
def jitter(coords, sigma=0.5):
    return coords + np.random.normal(scale=sigma, size=coords.shape)


'''
Вращение молекулы
'''
def translate_rotate(coords, rot_angle_deg=20.0, axis='z', trans=(1.0, 2.0, 3.0)):
    theta = math.radians(rot_angle_deg)
    if axis == 'z':
        R = np.array([[math.cos(theta), -math.sin(theta), 0],
                      [math.sin(theta), math.cos(theta), 0],
                      [0, 0, 1]])
    elif axis == 'x':
        R = np.array([[1, 0, 0],
                      [0, math.cos(theta), -math.sin(theta)],
                      [0, math.sin(theta), math.cos(theta)]])
    else:
        R = np.array([[math.cos(theta), 0, math.sin(theta)],
                      [0, 1, 0],
                      [-math.sin(theta), 0, math.cos(theta)]])
    t = np.array(trans)
    return coords @ R + t
#Генераторы синтетических молекул (для тестов)===================================================

# Дополнительная утилита: сгенерировать последовательность трехбуквенных имен аминокислот длины n
def generate_resnames(n):
    # Небольшой набор распространённых триплетов, будем их циклически чередовать
    pool = ["ALA","GLY","SER","THR","VAL","LEU","ILE","ASP","GLU","LYS","ARG","PHE","TYR","PRO","ASN","GLN","CYS","MET","HIS"]
    return [pool[i % len(pool)] for i in range(n)]

#Генератор тестов=======================================================================
'''
Запустить выравнивание для пары (P, Q_input).
Политика именования файлов:
    - исходный Q (до отдельного поворота) сохраняется как {case_name}_Q.pdb
    - повернутая версия Q (используемая для выравнивания) сохраняется как {case_name}_Q_rotXdeg_before.pdb
    - итоговая выровненная Q сохраняется как {case_name}_QP_aligned.pdb
'''
def run_test_case(case_name, P, Q_input, out_dir="tm_tests", verbose=True):
    os.makedirs(out_dir, exist_ok=True)

    #Печатаем заголовок теста
    print(f"Тестовый кейс: {case_name}")
    print(f"Длины: len(P)={len(P)}, len(Q)={len(Q_input)}")

    # --- генерируем имена резидю для P и Q (чтобы в pdb были разные аминокислоты) ---
    resnames_P = generate_resnames(len(P))
    resnames_Q = generate_resnames(len(Q_input))

    #Сохраняем оригинальный Q во входной форме (до дополнительного поворота), имя простое {case}_Q.pdb
    orig_q_path = os.path.join(out_dir, f"{case_name}_Q.pdb")
    write_pdb_ca(Q_input, orig_q_path, chain_id='B', resnames=resnames_Q)
    if verbose:
        print(f" Сохранён исходный Q (до дополнительного поворота): {orig_q_path}")

    #Выбираем случайный угол в диапазоне [-15, +15] градусов, который мы применим дополнительно
    rot_angle = random.uniform(-15.0, 15.0)
    rot_axis = 'z'  #Ось вращения 

    #Применяем вращение к Q_input и сохраняем результат (файл использован как вход для алгоритма)
    Q_rot = rotate_coords(Q_input, rot_angle, axis=rot_axis)
    q_rot_path = os.path.join(out_dir, f"{case_name}_Q_rot{rot_angle:.1f}deg_before.pdb")
    write_pdb_ca(Q_rot, q_rot_path, chain_id='B', resnames=resnames_Q)
    if verbose:
        print(f" Повернута Q на {rot_angle:.1f}grad вокруг оси {rot_axis}; сохранено: {q_rot_path}")

    #Теперь используем повернутую Q как фактическую Q для анализа
    Q = Q_rot

    #Генерация seeds-------------------
    #SS-основа
    ssP = ca_based_ss(P)
    ssQ = ca_based_ss(Q)
    inds1_ss, inds2_ss = ss_dp_align(ssP, ssQ)
    seed_ss = pairs_from_inds(inds1_ss, inds2_ss)

    seed_gapless = gapless_threading_seed(P, Q)

    seed_random = []
    if len(P) >= 3 and len(Q) >= 3:
        a = random.randint(0, max(0, len(P) - 3))
        b = random.randint(0, max(0, len(Q) - 3))
        seed_random = [(a + i, b + i) for i in range(min(3, len(P) - a, len(Q) - b))]

    seeds = [("SS-DP", seed_ss), ("Gapless", seed_gapless), ("RandomFrag", seed_random)]
    results = []
    for label, seed in seeds:
        if verbose:
            print(f" Запуск seed: {label} (пар {len(seed)})")
        pairs, tm, rmsd, Qtr, history = heuristic_iter(P, Q, seed, max_iter=10, gap_open=-0.6, verbose=verbose)
        results.append((label, pairs, tm, rmsd, Qtr, history))
        if verbose:
            print(f"  -> результат: пары {len(pairs)}, TM {tm:.6f}, RMSD {rmsd:.4f}")

    #Выбираем лучший результат по TM (максимальное значение)
    best = max(results, key=lambda x: x[2] if x[2] is not None else -np.inf)
    label, pairs_best, tm_best, rmsd_best, Qtr_best, hist_best = best

    print("*** Лучший seed:", label)
    print(f" TM-like: {tm_best:.6f}; RMSD: {rmsd_best:.4f}; совпадений: {len(pairs_best)}")

    #Сохраняем эталон P и итоговую выровненную Q в PDB (упрощённые имена)
    write_pdb_ca(P, os.path.join(out_dir, f"{case_name}_P.pdb"), chain_id='A', resnames=resnames_P)
    aligned_name = os.path.join(out_dir, f"{case_name}_QP_aligned.pdb")
    # для выровненного Q используем те же resnames, что и у исходного Q_input (по позиции)
    write_pdb_ca(Qtr_best, aligned_name, chain_id='B', resnames=resnames_Q)
    if verbose:
        print(f" Сохранён выровненный Q: {aligned_name}")

    #Печатаем текстовое выравнивание (первые пары) и историю итераций
    print("Текстовое выравнивание (первые пары):")
    print_alignment_pairs(P, Qtr_best, pairs_best, thr=5.0, show_top=200)

    if len(hist_best) > 0:
        print("История итераций (iter, tm, rmsd, num_pairs):")
        for it, tm, rmsd, npairs in hist_best:
            print(f"  {it:2d}    {tm:8.6f}   {rmsd:6.4f}    {npairs}")
    else:
        print(" История итераций отсутствует.")

    #Возвращаем словарь с результатами теста 
    return {
        "case": case_name,
        "best_label": label,
        "pairs": pairs_best,
        "tm": tm_best,
        "rmsd": rmsd_best,
        "Q_aligned": Qtr_best,
        "rot_angle": rot_angle,
        "rot_axis": rot_axis
    }
#Генератор тестов=======================================================================

#Запуск набора тестов=======================================================================
#Кортеж тестов
tests = []

#1) helix vs rotated+noisy helix 
helix1 = generate_helix(30, noise=0.02) #референсная спираль
helix2 = translate_rotate(helix1, rot_angle_deg=25.0, axis='z', trans=(5.0, -2.0, 1.0)) #заранее повернем и сдвинем
helix2 = jitter(helix2, sigma=0.2) #добавим шум
tests.append(("helix_rotated", helix1, helix2))

#2) helix с вставками (тест для threading)
helix3 = generate_helix(24, noise=0.01)
helix3_ins = add_random_insertions(helix3, num_insert=4, max_shift=1.0) #просто генерация вставок
helix3_rot = translate_rotate(helix3, rot_angle_deg=15, axis='z', trans=(2.0, 1.0, -0.5))
helix3_rot_j = jitter(helix3_rot, sigma=0.25)
tests.append(("helix_with_inserts", helix3, helix3_rot_j))

#3) strand vs strand с сдвигом и шумом
strand1 = generate_strand(18)
strand2 = translate_rotate(strand1, rot_angle_deg=180, axis='x', trans=(0.0, 3.0, 2.0))
strand2 = jitter(strand2, sigma=0.3)
strand2_ins = add_random_insertions(strand2, num_insert=2, max_shift=2.5)
tests.append(("strand_shifted", strand1, strand2_ins))

#4) mixed: helix + strand concatenated vs noisy variant (высокая сложность)
mixed1 = np.vstack([generate_helix(12, noise=0.02), generate_strand(12)])
mixed2 = translate_rotate(mixed1, rot_angle_deg=40, axis='y', trans=(3.0, -1.0, 2.0))
mixed2 = jitter(mixed2, sigma=0.4)
mixed2 = add_random_insertions(mixed2, num_insert=3, max_shift=2.0)
tests.append(("mixed_complex", mixed1, mixed2))

#Директория для вывода
out_dir = "tm_align_sintetic_tests"
os.makedirs(out_dir, exist_ok=True)

#Список для итогов
summary = []
#Запуск тестов
for case_name, P, Q in tests:
    res = run_test_case(case_name, P, Q, out_dir=out_dir, verbose=True)
    summary.append(res)

print("Таблица тестов")
for s in summary:
    print(f"{s['case']:20s} | best_seed {s['best_label']:10s} | tm {s['tm']:.6f} | rmsd {s['rmsd']:.6f} | pairs {len(s['pairs'])} | rot {s['rot_angle']:.6f}deg")
print("PDB файлы сохранены в директории:", out_dir)
#Запуск набора тестов=======================================================================
