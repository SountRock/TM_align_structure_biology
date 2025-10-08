"""
TM-align прототип, адаптированный для работы с реальными PDB-файлами (ну я надеюсь :))
P.S. Да нормально все
"""
import sys
import math
import random
import os
import re

import numpy as np
from numpy.linalg import svd

from pymol import cmd

#Небольшой numpy-заменитель для scipy.spatial.distance.cdist 
'''
Простая реализация только для эвклидовых расстояний между наборами точек A (n,3) и B (m,3).
Возвращает матрицу (n,m) попарных расстояний. Нужен чтобы просто лишний раз не устанавливать в pymol scipy
'''
def cdist_np(A, B):
    if A is None or B is None:
        return np.empty((0,0))
    A = np.asarray(A)
    B = np.asarray(B)
    if A.size == 0 or B.size == 0:
        return np.zeros((A.shape[0], B.shape[0]))
    #(a-b)^2 = a^2 + b^2 - 2ab
    aa = np.sum(A**2, axis=1)[:, None] #(n,1)
    bb = np.sum(B**2, axis=1)[None, :] #(1,m)
    ab = A @ B.T #(n,m)
    D2 = aa + bb - 2.0 * ab
    D2[D2 < 0] = 0.0
    return np.sqrt(D2)


'''
Прочитать model в pymol и вернуть:
    - atoms: список словарей для каждой строки ATOM/HETATM с полями:
    serial, name, resname, chain, resseq, icode, x,y,z, occupancy, bfactor, element, altloc, line_idx (оригинальная позиция)
    - ca_coords: numpy array (N_ca,3) координат C-alpha в порядке появления
    - ca_reskeys: список идентификаторов остатков, соответствующих CA (tuple: (chain,resseq,icode))
    - resid_to_atom_indices: словарь mapping resid_key -> list of atom indices in atoms list (включая CA)
chain: если указан - фильтруем по цепи.
'''
def read_mod_atoms(objname, chain=None):
    atoms = [] #Список всех атомов (словарей)
    ca_coords = [] #Координаты только Calpha
    ca_reskeys = [] #Ключи остатков (chain, resseq, icode) для Calpha
    resid_to_atom_indices = {} #mapping остаток -> индексы атомов в atoms

    model = cmd.get_model(objname)

    #Проходим по атомам модели и собираем те же поля, что были при разборе PDB-файла
    for idx, a in enumerate(model.atom):
        #Имя атома (например, "CA", "N", "CB" и т.п.)
        atom_name = a.name.strip()
        #Альтернативная позиция
        altloc = getattr(a, "alt", "") or ""
        #Имя остатка (ALA, GLY и т.д.)
        resname = getattr(a, "resn", "") or ""
        #Идентификатор цепи
        chain_id = getattr(a, "chain", "") or ""
        #Номер остатка (строка)
        resseq = str(getattr(a, "resi", "")) or ""
        icode = getattr(a, "icode", "") or ""

        #Координаты
        x, y, z = a.coord

        #Некоторые поля могут быть не заполнены - пытаемся распарсить, иначе None
        try:
            serial = int(getattr(a, "serial", idx+1))
        except Exception:
            serial = idx + 1

        occupancy = getattr(a, "q", None)
        bfactor = getattr(a, "b", None)
        element = getattr(a, "elem", "") or getattr(a, "symbol", "") or ""

        #Фильтруем по цепи, если указана 
        if chain is not None and chain_id != chain:
            continue

        #Собираем словарь с информацией об атоме
        atom = {
            "orig_line": None, 
            "line_idx": idx,                 
            "serial": serial,
            "name": atom_name,
            "altloc": altloc,
            "resname": resname,
            "chain": chain_id,
            "resseq": resseq,
            "icode": icode,
            "x": x,
            "y": y,
            "z": z,
            "occupancy": occupancy,
            "bfactor": bfactor,
            "element": element
        }

        #Добавляем атом в общий список
        atom_index = len(atoms)
        atoms.append(atom)

        #Формируем ключ остатка - используем tuple (chain, resseq, icode)
        resid_key = (chain_id, resseq, icode)
        #Добавляем индекс атома в mapping остатка
        resid_to_atom_indices.setdefault(resid_key, []).append(atom_index)

        #Если это C-alpha — сохраняем отдельно в список Calpha (упорядоченно по модели)
        if atom_name == "CA":
            ca_coords.append([x, y, z])
            ca_reskeys.append(resid_key)

    #Преобразуем список Calpha в numpy array для удобства геометрических операций
    if len(ca_coords) == 0:
        ca_coords_arr = np.empty((0,3))
    else:
        ca_coords_arr = np.array(ca_coords)

    #Возвращаем всё необходимое для последующей работы
    return atoms, ca_coords_arr, ca_reskeys, resid_to_atom_indices

'''
Записать PDB, подставляя новые координаты для атомов.
Вход:
    atoms - список atom dicts как в read_pdb_atoms
    transformed_coords - numpy array с новыми координатами
'''
def write_pdb_atoms_transformed(atoms, transformed_coords, out_path):
    out_lines = []

    #Для каждого атома подставляем соответствующие новые координаты
    for atom, coords in zip(atoms, transformed_coords):
        #Извлекаем поля с сохранённого словаря
        serial = atom["serial"] if atom["serial"] is not None else 0
        name = atom["name"]
        altloc = atom["altloc"] or ""
        resname = atom["resname"] or "UNK"
        chain = atom["chain"] or ""
        resseq = atom["resseq"] or ""
        icode = atom["icode"] or ""
        #Новые координаты (гарантируем float)
        x, y, z = float(coords[0]), float(coords[1]), float(coords[2])
        occ = atom["occupancy"]
        bfac = atom["bfactor"]
        element = atom["element"] or ""

        #Формирование строки: стараемся придерживаться PDB-выравнивания колонок. Все по минимуму
        line = f"ATOM  {serial:5d} {name:>4s}{altloc:1s}{resname:>3s} {chain:1s}{resseq:>4s}{icode:1s}   " \
               f"{x:8.3f}{y:8.3f}{z:8.3f}{('' if occ is None else f'{occ:6.2f}')}{('' if bfac is None else f'{bfac:6.2f}'):>6s}           {element:>2s}"

        out_lines.append(line.rstrip() + "\n")

    with open(out_path, 'w') as f:
        for L in out_lines:
            f.write(L)
        f.write("END \n")

'''
Нормировочная функция d0(L) из статьи TM-score. Возвращает порог d0 для размера L_ref.
'''
def d0_factor(L_ref):
    if L_ref <= 21:
        return 0.5
    return 1.24 * (L_ref - 15) ** (1.0/3.0) - 1.8

'''
Kabsch algorithm (взвешенная версия):
    - P и Q — двумерные массивы (N,3) соответствующих точек
    - weights — необязательный вектор (N,) с неотрицательными весами
Возвращает:
    - R (3x3) ортогональная матрица вращения
    - t (3,) вектор трансляции
Минимизирует взвешенное среднеквадратичное отклонение между P и Q@R + t.
'''
def kabsch(P, Q, weights=None):
    #Защита от пустых массивов
    if len(P) == 0:
        return np.eye(3), np.zeros(3)

    #Базовые веса = 1 если не заданы
    if weights is None:
        weights = np.ones(len(P))

    #Суммарный вес
    W = np.sum(weights)
    #Если суммарный вес равен нулю — заменяем на равные веса
    if W == 0:
        weights = np.ones(len(P))
        W = len(P)

    #Вычисляем взвешенные центроиды
    P_cent = np.sum(P * weights[:, None], axis=0) / W
    Q_cent = np.sum(Q * weights[:, None], axis=0) / W

    #Центрируем точки
    Pc = P - P_cent
    Qc = Q - Q_cent

    #Ковариационная матрица H (взвешенная)
    H = (Qc * weights[:, None]).T @ Pc

    #SVD разложение H = U S Vt
    U, S, Vt = svd(H)

    #Матрица вращения R = U @ Vt
    R = U @ Vt

    #Защита от отражения (determinant < 0)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt

    #Трансляция t так, чтобы Q_cent@R + t = P_cent
    t = P_cent - Q_cent @ R

    return R, t

'''
Применить трансформацию к массиву координат coords
'''
def apply_transform_coords(coords, R, t):
    if coords is None or len(coords) == 0:
        return np.empty((0,3))
    return coords @ R + t

'''
Простая CA-only эвристика вторичной структуры:
    - используем расстояние между i и i+2 в качестве прокси:
        d < 5.5 -> 'H'
        d > 7.5 -> 'E'
        иначе   -> 'C'
Возвращает список символов длины len(coords).
'''
def ca_based_ss(coords):
    n = len(coords)
    ss = ['C'] * n
    if n < 3:
        return ss
    for i in range(n-2):
        d2 = np.linalg.norm(coords[i] - coords[i+2])
        if d2 < 5.5:
            ss[i+1] = 'H'
        elif d2 > 7.5:
            ss[i+1] = 'E'
        else:
            ss[i+1] = 'C'
    return ss

'''
Needleman-Wunsch DP по последовательностям вторичных структур.
Возвращает два aligned-list inds1, inds2 где -1 обозначает gap.
'''
def ss_dp_align(ss1, ss2, gap_open=-1.0):
    n, m = len(ss1), len(ss2)
    dp = np.full((n+1, m+1), -np.inf)
    dp[0,0] = 0.0
    # инициализация краёв
    for i in range(1, n+1):
        dp[i,0] = dp[i-1,0] + gap_open
    for j in range(1, m+1):
        dp[0,j] = dp[0,j-1] + gap_open
    #Наполнение таблицы
    for i in range(1, n+1):
        for j in range(1, m+1):
            match = dp[i-1,j-1] + (1.0 if ss1[i-1] == ss2[j-1] else 0.0)
            delete = dp[i-1,j] + gap_open
            insert = dp[i,j-1] + gap_open
            dp[i,j] = max(match, delete, insert)
    #Обратный проход
    i,j = n,m
    inds1, inds2 = [], []
    tol = 1e-6
    while i>0 or j>0:
        if i>0 and j>0 and abs(dp[i,j] - (dp[i-1,j-1] + (1.0 if ss1[i-1]==ss2[j-1] else 0.0))) < tol:
            inds1.append(i-1); inds2.append(j-1); i-=1; j-=1
        elif i>0 and abs(dp[i,j] - (dp[i-1,j] + gap_open)) < tol:
            inds1.append(i-1); inds2.append(-1); i-=1
        else:
            inds1.append(-1); inds2.append(j-1); j-=1
    inds1.reverse(); inds2.reverse()
    return inds1, inds2

'''
Needleman-Wunsch DP на матрице похожести S (float matrix n x m).
S[i,j] обычно = 1 / (1 + (d_ij/d0)^2).
Возвращает aligned indices inds1, inds2 и итоговый dp-скор dp[n,m].
'''
def dp_align_similarity(S, gap_open=-0.6):
    n, m = S.shape
    dp = np.full((n+1, m+1), -np.inf)
    dp[0,0] = 0.0
    for i in range(1, n+1):
        dp[i,0] = dp[i-1,0] + gap_open
    for j in range(1, m+1):
        dp[0,j] = dp[0,j-1] + gap_open
    for i in range(1, n+1):
        for j in range(1, m+1):
            match = dp[i-1,j-1] + S[i-1,j-1]
            delete = dp[i-1,j] + gap_open
            insert = dp[i,j-1] + gap_open
            dp[i,j] = max(match, delete, insert)
    i,j = n,m
    inds1, inds2 = [], []
    tol = 1e-6
    while i>0 or j>0:
        if i>0 and j>0 and abs(dp[i,j] - (dp[i-1,j-1] + S[i-1,j-1])) < tol:
            inds1.append(i-1); inds2.append(j-1); i-=1; j-=1
        elif i>0 and abs(dp[i,j] - (dp[i-1,j] + gap_open)) < tol:
            inds1.append(i-1); inds2.append(-1); i-=1
        else:
            inds1.append(-1); inds2.append(j-1); j-=1
    inds1.reverse(); inds2.reverse()
    return inds1, inds2, dp[n,m]

'''
Преобразовать aligned-index-list'ы inds1, inds2 (с -1 = gaps) в список реальных пар (i,j). 
Lля последующего вычисления TM и применения Kabsch.
'''
def pairs_from_inds(inds1, inds2):
    pairs = []
    for a,b in zip(inds1, inds2):
        if a != -1 and b != -1:
            pairs.append((a,b))
    return pairs

'''
Gapless threading seed:
    - сдвигаем короткую цепь вдоль длинной,
    - для каждого offset делаем Kabsch и считаем TM-like score,
    - возвращаем лучший offset как seed (список пар).
Используется как быстрый эвристический старт.
'''
def gapless_threading_seed(P, Q):

    if len(P) == 0 or len(Q) == 0:
        return []
    swapped = False
    # обозначаем A — короткую, B — длинную (чтобы сдвигать A по B)
    if len(P) <= len(Q):
        A,B = P,Q
    else:
        A,B = Q,P
        swapped = True
    LA, LB = len(A), len(B)
    best_score = -np.inf
    best_pairs = []
    Lmax = max(len(P), len(Q))
    #Пробуем все возможные размещения короткого фрагмента на длинной цепи
    for offset in range(LB - LA + 1):
        Bslice = B[offset:offset+LA]
        R,t = kabsch(A, Bslice)
        B_al = apply_transform_coords(Bslice, R, t)
        d = np.linalg.norm(A - B_al, axis=1)
        d0 = d0_factor(min(len(P), len(Q)))
        if d0 == 0:
            d0 = 0.5
        score = np.sum(1.0 / (1.0 + (d / d0)**2)) / Lmax
        if score > best_score:
            best_score = score
            if not swapped:
                best_pairs = [(i, offset + i) for i in range(LA)]
            else:
                best_pairs = [(offset + i, i) for i in range(LA)]
    return best_pairs

'''
Вычисление TM-score и RMSD по списку пар (i,j).
Порядок действий:
    - строим P_mat, Q_mat по парам,
    - делаем финальный Kabsch (чтобы аккуратно получить d_i),
    - считаем d_i и суммируем 1/(1 + (d_i/d0)^2),
    - нормируем по denom (max(len(P),len(Q_trans)) по умолчанию).
Возвращает tuple (tm, rmsd).
'''
def tm_score_from_pairs(P, Q_trans, pairs, normalize='max'):
    if len(pairs) == 0:
        return -np.inf, np.nan
    P_mat = np.array([P[i] for (i,j) in pairs])
    Q_mat = np.array([Q_trans[j] for (i,j) in pairs])
    R,t = kabsch(P_mat, Q_mat)
    Q_al = apply_transform_coords(Q_mat, R, t)
    dists = np.linalg.norm(P_mat - Q_al, axis=1)
    d0 = d0_factor(min(len(P), len(Q_trans)))
    if d0 == 0:
        d0 = 0.5
    denom = max(len(P), len(Q_trans)) if normalize == 'max' else min(len(P), len(Q_trans))
    tm = np.sum(1.0 / (1.0 + (dists / d0)**2)) / denom
    rmsd = np.sqrt(np.mean(dists**2))
    return tm, rmsd

'''
Основной эвристический цикл (ядро TM-align).
Вход:
    P_ca, Q_ca - numpy arrays формы (N,3) и (M,3) координат Calpha двух структур.
    init_pairs - стартовый seed (список пар (i,j)), может быть пуст.
    max_iter - максимальное число итераций.
    gap_open - штраф за разрыв в DP на S.
    verbose - печатать прогресс итераций.
Алгоритм итерации:
    1) Если нет пар - сгенерировать gapless seed.
    2) Из текущих пар собрать P_mat, Q_mat.
    3) Вычислить расстояния d_curr и d0.
    4) Построить веса w_k = 1/(1+(d_k/d0)^2).
    5) Сделать взвешенный Kabsch (TM-rotation) -> R,t.
    6) Применить R,t ко всей Q_ca -> Q_trans.
    7) Построить матрицу расстояний D и похожести S = 1/(1+(D/d0)^2).
    8) Запустить DP на S -> получить новое выравнивание.
    9) Проверить сходимость (если пары не меняются) или идти дальше.
Возвращаем:
      pairs, tm_final, rmsd_final, Q_trans (последняя), history, final_R, final_t

'''
def heuristic_iter(P_ca, Q_ca, init_pairs, max_iter=10, gap_open=-0.6, verbose=False):

    #Защита от пустых входов
    if len(P_ca) == 0 or len(Q_ca) == 0:
        return [], -np.inf, np.nan, Q_ca.copy(), [], np.eye(3), np.zeros(3)

    #Работаем с копией seed'ов (чтобы не модифицировать входной объект)
    pairs = list(init_pairs) if init_pairs else []
    Q_trans = Q_ca.copy()
    prev_pairs = None
    history = []
    final_R = np.eye(3)
    final_t = np.zeros(3)

    for it in range(1, max_iter+1):
        #При отсутствии пар — пробуем gapless threading
        if len(pairs) == 0:
            pairs = gapless_threading_seed(P_ca, Q_ca)
            if len(pairs) == 0:
                break

        #Формируем матрицы соответствующих точек по текущим парам
        P_mat = np.array([P_ca[i] for (i,j) in pairs])
        Q_mat = np.array([Q_ca[j] for (i,j) in pairs])

        #Текущие расстояния по парам
        d_curr = np.linalg.norm(P_mat - Q_mat, axis=1)

        #Вычисляем d0 для нормировки
        d0 = d0_factor(min(len(P_ca), len(Q_ca)))
        if d0 == 0:
            d0 = 0.5

        #Веса для взвешенного Kabsch — пары с меньшими расстояниями более важны
        weights = 1.0 / (1.0 + (d_curr / d0)**2)

        #Находим R,t (взвешенный Kabsch) — это TM-rotation шаг
        R, t = kabsch(P_mat, Q_mat, weights=weights)

        #Сохраняем последний найденный R,t — это финальная трансформация для всех атомов
        final_R, final_t = R, t

        #Применяем эту трансформацию ко всем CA мобильной цепи, чтобы построить S
        Q_trans = apply_transform_coords(Q_ca, R, t)

        #Пполная матрица попарных расстояний между P и Q_trans
        D = cdist_np(P_ca, Q_trans)

        #Формула похожести (как в TM-align)
        S = 1.0 / (1.0 + (D / d0)**2)

        #DP на S -> получаем aligned indices
        inds1, inds2, dp_score = dp_align_similarity(S, gap_open=gap_open)

        #Превращаем aligned lists в список пар (i,j)
        new_pairs = pairs_from_inds(inds1, inds2)

        #Логируем текущее значение tm и rmsd по новым парам
        tm_now, rmsd_now = tm_score_from_pairs(P_ca, Q_trans, new_pairs)
        history.append((it, tm_now, rmsd_now, len(new_pairs)))

        if verbose:
            print(f" Итерация {it}: пары {len(new_pairs)}, TM {tm_now:.6f}, RMSD {rmsd_now:.4f}")

        #Проверка сходимости: если выравнивание не меняется — выходим
        if new_pairs == pairs or new_pairs == prev_pairs:
            pairs = new_pairs
            break

        #Обновляем для следующей итерации
        prev_pairs = pairs
        pairs = new_pairs

    #Финальные оценки по последнему Q_trans и парам
    tm_final, rmsd_final = tm_score_from_pairs(P_ca, Q_trans, pairs)
    return pairs, tm_final, rmsd_final, Q_trans, history, final_R, final_t

'''
Печать выровненных пар (по Calpha) в табличном виде:
i  j  dist(A) mark
mark '|' — если dist <= thr, иначе '.'
В конце печатаем summary: число совпадений, RMSD и TM-like значение.
'''
def print_alignment_pairs(P, Q, pairs, thr=5.0, show_top=200):

    if len(pairs) == 0:
        print(" Нет сопоставленных пар.")
        return

    print("  i   j    dist(A)  mark")
    for idx,(i,j) in enumerate(pairs):
        if idx >= show_top:
            break
        d = np.linalg.norm(P[i] - Q[j])
        mark = '|' if d <= thr else '.'
        print(f"{i:4d} {j:4d}   {d:7.3f}   {mark}")

    dists = np.array([np.linalg.norm(P[i] - Q[j]) for (i,j) in pairs])
    rmsd = np.sqrt(np.mean(dists**2)) if len(dists)>0 else np.nan
    d0 = d0_factor(min(len(P), len(Q)))
    if d0 == 0:
        d0 = 0.5
    tm = np.sum(1.0 / (1.0 + (dists / d0)**2)) / max(len(P), len(Q)) if len(dists)>0 else -np.inf
    print(f" Совпадений: {len(pairs)}; RMSD: {rmsd:.3f} A; TM-like: {tm:.4f}")


#Главный метод====================================================================
'''
Выполнить выравнивание пары PDB:
    obj_ref - имя объекта PyMOL референсного (P)
    obj_mbl - имя объекта PyMOL мобильного (Q)
    ref_chain, mbl_chain - опционально выбрать конкретные цепи
Возвращает словарь с результатами и пути к файлам.B
'''
def run_pair_alignment(obj_ref, obj_mbl, out_dir, ref_chain=None, mbl_chain=None, verbose=True):
  
    os.makedirs(out_dir, exist_ok=True)

    #Читаем объекты PyMOL и извлекаем списки атомов и CA
    atoms_ref, ca_ref, ca_ref_reskeys, resid_to_atoms_ref = read_mod_atoms(obj_ref, chain=ref_chain)
    atoms_mbl, ca_mbl, ca_mbl_reskeys, resid_to_atoms_mbl = read_mod_atoms(obj_mbl, chain=mbl_chain)

    #Формируем имена выходных файлов (копии исходников)
    base_ref = os.path.splitext(os.path.basename(obj_ref))[0]
    base_mbl = os.path.splitext(os.path.basename(obj_mbl))[0]
    ref_copy = os.path.join(out_dir, f"{base_ref}_ref.pdb")
    mbl_copy = os.path.join(out_dir, f"{base_mbl}_mobile_before.pdb")

    #Простая запись копий: записываем ATOM-блоки 
    write_pdb_atoms_transformed(atoms_ref, np.array([[a["x"], a["y"], a["z"]] for a in atoms_ref]), ref_copy)
    write_pdb_atoms_transformed(atoms_mbl, np.array([[a["x"], a["y"], a["z"]] for a in atoms_mbl]), mbl_copy)
    if verbose:
        print(f"Saved copies: {ref_copy}, {mbl_copy}")

    ssP = ca_based_ss(ca_ref)
    ssQ = ca_based_ss(ca_mbl)
    inds1_ss, inds2_ss = ss_dp_align(ssP, ssQ)
    seed_ss = pairs_from_inds(inds1_ss, inds2_ss)

    seed_gapless = gapless_threading_seed(ca_ref, ca_mbl)

    #Небольшой случайный фрагмент, пусть будет длиной до 3
    seed_random = []
    if ca_ref.shape[0] >= 3 and ca_mbl.shape[0] >= 3:
        a = random.randint(0, max(0, ca_ref.shape[0]-3))
        b = random.randint(0, max(0, ca_mbl.shape[0]-3))
        seed_random = [(a+i, b+i) for i in range(min(3, ca_ref.shape[0]-a, ca_mbl.shape[0]-b))]

    seeds = [("SS-DP", seed_ss), ("Gapless", seed_gapless), ("RandomFrag", seed_random)]
    results = []

    #Пробегаем по каждому seed и запускаем эвристику
    for label, seed in seeds:
        if verbose:
            print(f" Запуск seed: {label} (пар {len(seed)})")
        pairs, tm, rmsd, Q_trans, history, final_R, final_t = heuristic_iter(ca_ref, ca_mbl, seed, max_iter=10, gap_open=-0.6, verbose=verbose)
        results.append((label, pairs, tm, rmsd, Q_trans, history, final_R, final_t))
        if verbose:
            print(f"  -> результат: пары {len(pairs)}, TM {tm}, RMSD {rmsd}")

    #Выбираем лучший результат по TM (максимум)
    best = max(results, key=lambda x: x[2] if x[2] is not None else -np.inf)
    label, pairs_best, tm_best, rmsd_best, Qtr_best, hist_best, R_best, t_best = best
    if verbose:
        print("*** Лучший seed:", label)
        print(f" TM-like: {tm_best}; RMSD: {rmsd_best}; совпадений: {len(pairs_best)}")

    #Применяем найденную трансформацию ко всем атомам мобильной структуры 
    mbl_coords_orig = np.array([[a["x"], a["y"], a["z"]] for a in atoms_mbl])
    mbl_coords_trans = apply_transform_coords(mbl_coords_orig, R_best, t_best)

    #Сохраняем выровненный мобильный PDB (все атрибуты атомов остаются неизменными кроме координат)
    aligned_path = os.path.join(out_dir, f"{base_mbl}_mobile_aligned.pdb")
    write_pdb_atoms_transformed(atoms_mbl, mbl_coords_trans, aligned_path)
    if verbose:
        print(f"Сохранён выровненный mobile PDB: {aligned_path}")

    #Ппечатаем текстовое выравнивание и историю итераций для выбранного лучшего seed
    print("Текстовое выравнивание (первые пары):")
    print_alignment_pairs(ca_ref, Qtr_best, pairs_best, thr=5.0, show_top=200)
    if len(hist_best) > 0:
        print("История итераций (iter, tm, rmsd, num_pairs):")
        for it, tm, rmsd, npairs in hist_best:
            print(f"  {it}    {tm}   {rmsd}    {npairs}")
    else:
        print(" История итераций отсутствует.")

    #Возвращаем информацию о проделанной работе
    return {
        "ref_copy": ref_copy,
        "mobile_before": mbl_copy,
        "mobile_aligned": aligned_path,
        "best_seed": label,
        "tm": tm_best,
        "rmsd": rmsd_best,
        "pairs": pairs_best,
        "R": R_best,
        "t": t_best
    }


'''
pdb_ref = "1TIE"
pdb_mbl = "4FGF"

out_dir = "tm_align_pymol_out"
os.makedirs(out_dir, exist_ok=True)

res = run_pair_alignment(pdb_ref, pdb_mbl, out_dir=out_dir, ref_chain=None, mbl_chain=None, verbose=True)
print("Результат:")
print(f" Ref copy (file): {res['ref_copy']}")
print(f" Mobile before (file): {res['mobile_before']}")
print(f" Mobile aligned (file): {res['mobile_aligned']}")
print(f" Best seed: {res['best_seed']}, TM {res['tm']}, RMSD {res['rmsd']}")

cmd.load(f"{out_dir}\\{pdb_mbl}_mobile_aligned.pdb", f"{pdb_mbl}_mobile_aligned")
cmd.load(f"{out_dir}\\{pdb_ref}_ref.pdb", f"{pdb_ref}_ref")
'''


'''
Минимальные примеры:
    tm_align_run 1TIE,4FGF
    tm_align_run 1TIE, 4FGF
    tm_align_run ref=1TIE, mbl=4FGF
    tm_align_run ref=1TIE,mbl=4FGF
    tm_align_run 1TIE 4FGF
'''
def tm_align_run(*args, **kwargs):
    #Если вызов через ключи
    if kwargs:
        pdb_ref = kwargs.get("ref")
        pdb_mbl = kwargs.get("mbl")
    else:
        pdb_ref = None
        pdb_mbl = None

    #Строим строку из всех аргументов (так легче разбирать далее, но лучше в будующем переписать)
    s = ' '.join(str(a) for a in args).strip()

    #Если ключей нет, ищем в строке pattern key=val
    if not (pdb_ref and pdb_mbl):
        m = re.findall(r'\b(\w+)\s*=\s*([\w\d]+)', s)
        for k, v in m:
            if k.lower() == "ref":
                pdb_ref = v
            elif k.lower() == "mbl":
                pdb_mbl = v

    #Если ключей ref и mbl нет
    if not (pdb_ref and pdb_mbl):
        toks = []
        for t in s.split():
            toks.extend([x.strip() for x in t.split(',') if x.strip()])
        if len(toks) >= 2:
            pdb_ref = pdb_ref or toks[0]
            pdb_mbl = pdb_mbl or toks[1]

    #Финальная проверка
    if not pdb_ref:
        print("Нужно указать ref (пример: ref=1TIE или 1TIE,4FGF).")
        return
    if not pdb_mbl:
        print("Нужно указать mbl (пример: mbl=4FGF или 1TIE,4FGF).")
        return

    out_dir = "tm_align_pymol_out"
    os.makedirs(out_dir, exist_ok=True)

    print(f"TM-align start: {pdb_ref} vs {pdb_mbl}")
    try:
        res = run_pair_alignment(pdb_ref, pdb_mbl,
                                 out_dir=out_dir,
                                 ref_chain=None,
                                 mbl_chain=None,
                                 verbose=True)
    except Exception as e:
        print("Exception при выполнении:")
        print(e)
        return

    print("Результат TM-align:")
    print(f"  Ref copy:        {res.get('ref_copy')}")
    print(f"  Mobile before:   {res.get('mobile_before')}")
    print(f"  Mobile aligned:  {res.get('mobile_aligned')}")
    print(f"  Best seed: {res.get('best_seed')}, TM={res.get('tm')}, RMSD={res.get('rmsd')}")

    try:
        aligned_file = os.path.join(out_dir, f"{pdb_mbl}_mobile_aligned.pdb")
        ref_file = os.path.join(out_dir, f"{pdb_ref}_ref.pdb")

        if os.path.exists(ref_file):
            cmd.load(ref_file, f"{pdb_ref}_ref")
        if os.path.exists(aligned_file):
            cmd.load(aligned_file, f"{pdb_mbl}_mobile_aligned")
        print(f"Загружены результаты выравниваня: {pdb_ref}_ref и {pdb_mbl}_mobile_aligned")
    except Exception as e:
        print('Exception при загрузке результатов:')
        print(e)
        return
    
cmd.extend("tm_align_run", tm_align_run)
print("Минимальные примеры:")
print("tm_align_run 1TIE,4FGF")
print("tm_align_run 1TIE, 4FGF")    
print("tm_align_run ref=1TIE, mbl=4FGF")      
print("tm_align_run ref=1TIE,mbl=4FGF")          
    