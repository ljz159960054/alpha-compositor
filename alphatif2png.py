import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Blend images with alpha channels in stages.")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=".",  # 默认为当前目录
        help="Base directory containing the 'output' folder (default: current directory)"
    )
    return parser.parse_args()
def main():
    args = parse_args()
    base_dir = os.path.abspath(args.base_dir)  # 转为绝对路径，避免相对路径混乱
    output_dir = os.path.join(base_dir, "output")

    # 素材目录
    x_dir = os.path.join(output_dir, "x")
    y_dir = os.path.join(output_dir, "y")
    a_dir = os.path.join(output_dir, "a")
    d_dir = os.path.join(output_dir, "d")
    txt_dir = os.path.join(output_dir, "txt")

    # 输出目录
    out_dir_1 = os.path.join(output_dir, "output_stage1")  # y+x
    out_dir_2 = os.path.join(output_dir, "output_stage2")  # y+x+a
    out_dir_3 = os.path.join(output_dir, "output_stage3")  # y+x+a+d
    out_dir_4 = os.path.join(output_dir, "output_stage4")  # y+x+d

    # 自动创建输出目录
    for d in [out_dir_1, out_dir_2, out_dir_3, out_dir_4]:
        os.makedirs(d, exist_ok=True)

    # TODO: 你的图像处理逻辑放这里
    print(f"Using base directory: {base_dir}")
    print(f"Output will be saved to: {output_dir}")

if __name__ == "__main__":
    main()

# 线程数
MAX_WORKERS = 16

# ================= 自适应正则：匹配 ST任意数字_任意字符+PNAP+ 作为分组KEY =================
# 适配：ST06_L+PNAP+  / ST03B_A+PNAP+ 所有变体
GROUP_REG = re.compile(r'(ST\d+_.+?\+PNAP\+)')

def get_group_key(name):
    m = GROUP_REG.search(name)
    return m.group(1) if m else None

# ================= 预加载TXT：第一行画布，第二行起按首数字 小在下大在上 =================
txt_group_map = {}
if os.path.exists(txt_dir):
    for txt_name in os.listdir(txt_dir):
        if not txt_name.endswith(".txt"):
            continue
        gk = get_group_key(txt_name)
        if not gk:
            continue
        txt_path = os.path.join(txt_dir, txt_name)
        layer_list = []
        canvas_w, canvas_h = 0, 0
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        if not lines:
            continue
        # 第一行：画布宽高
        canvas_w, canvas_h = map(int, lines[0].split())
        # 第二行开始：每行第一个数字=图层编号
        for line in lines[1:]:
            sp = line.split()
            if len(sp) >= 6:
                lay_num = int(sp[0])
                px, py, pw, ph = int(sp[1]), int(sp[2]), int(sp[3]), int(sp[4])
                lay_name = sp[5]
                layer_list.append((lay_num, lay_name, px, py, pw, ph))
        # 按图层编号升序：数字越小越先贴(下层)，越大越后贴(上层)
        layer_list.sort(key=lambda x: x[0])
        txt_group_map[gk] = {
            "cw": canvas_w,
            "ch": canvas_h,
            "layers": layer_list
        }

# 获取文件夹下tif列表
def get_tif_list(folder):
    if not os.path.exists(folder):
        return []
    return sorted([f for f in os.listdir(folder) if f.endswith(".tif")])

x_list = get_tif_list(x_dir)
y_list = get_tif_list(y_dir)
a_list = get_tif_list(a_dir)
d_list = get_tif_list(d_dir)

# ================= 图像读取 + Alpha透明混合 =================
def read_rgba(img_path):
    img = Image.open(img_path)
    arr = np.array(img, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
    elif arr.shape[-1] == 3:
        arr = np.concatenate([arr, np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)], axis=-1)
    return arr

def np_alpha_blend(bg_arr, fg_arr, x, y):
    bg_h, bg_w = bg_arr.shape[:2]
    fg_h, fg_w = fg_arr.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(bg_w, x + fg_w), min(bg_h, y + fg_h)
    if x1 >= x2 or y1 >= y2:
        return bg_arr

    fg_cut = fg_arr[y1 - y:y2 - y, x1 - x:x2 - x]
    bg_cut = bg_arr[y1:y2, x1:x2]

    fg_rgb = fg_cut[..., :3].astype(np.float32)
    fg_a = fg_cut[..., 3:4] / 255.0
    bg_rgb = bg_cut[..., :3].astype(np.float32)
    bg_a = bg_cut[..., 3:4] / 255.0

    out_a = fg_a + bg_a * (1 - fg_a)
    out_rgb = np.where(
        out_a > 0,
        (fg_rgb * fg_a + bg_rgb * bg_a * (1 - fg_a)) / out_a,
        bg_rgb
    )
    out_rgb = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out_a = np.clip(out_a * 255, 0, 255).astype(np.uint8)

    bg_arr[y1:y2, x1:x2] = np.concatenate([out_rgb, out_a], axis=-1)
    return bg_arr

def paste_one_layer(canvas, img_path, target_lay_name, layer_list):
    for lay_num, lay_name, px, py, tw, th in layer_list:
        if lay_name == target_lay_name:
            fg_arr = read_rgba(img_path)
            if fg_arr.shape[1] != tw or fg_arr.shape[0] != th:
                fg_img = Image.fromarray(fg_arr).resize((tw, th), Image.LANCZOS)
                fg_arr = np.array(fg_img, dtype=np.uint8)
            return np_alpha_blend(canvas, fg_arr, px, py)
    return canvas

# ================= 四阶段合成任务 =================
# 阶段1：y + x
def task_stage1(y_name, x_name, group_key):
    cfg = txt_group_map[group_key]
    cw, ch = cfg["cw"], cfg["ch"]
    lay_sorted = cfg["layers"]
    file_path_map = {
        y_name: os.path.join(y_dir, y_name),
        x_name: os.path.join(x_dir, x_name)
    }
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    for lay_num, lay_name, _, _, _, _ in lay_sorted:
        if lay_name in file_path_map:
            canvas = paste_one_layer(canvas, file_path_map[lay_name], lay_name, lay_sorted)
    save_name = f"{os.path.splitext(y_name)[0]}_{os.path.splitext(x_name)[0]}.tif"
    save_path = os.path.join(out_dir_1, save_name)
    Image.fromarray(canvas).save(save_path)

# 阶段2：y + x + a
def task_stage2(y_name, x_name, a_name, group_key):
    cfg = txt_group_map[group_key]
    cw, ch = cfg["cw"], cfg["ch"]
    lay_sorted = cfg["layers"]
    file_path_map = {
        y_name: os.path.join(y_dir, y_name),
        x_name: os.path.join(x_dir, x_name),
        a_name: os.path.join(a_dir, a_name)
    }
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    for lay_num, lay_name, _, _, _, _ in lay_sorted:
        if lay_name in file_path_map:
            canvas = paste_one_layer(canvas, file_path_map[lay_name], lay_name, lay_sorted)
    save_name = f"{os.path.splitext(y_name)[0]}_{os.path.splitext(x_name)[0]}_{os.path.splitext(a_name)[0]}.tif"
    save_path = os.path.join(out_dir_2, save_name)
    Image.fromarray(canvas).save(save_path)

# 阶段3：y + x + a + d
def task_stage3(y_name, x_name, a_name, d_name, group_key):
    cfg = txt_group_map[group_key]
    cw, ch = cfg["cw"], cfg["ch"]
    lay_sorted = cfg["layers"]
    file_path_map = {
        y_name: os.path.join(y_dir, y_name),
        x_name: os.path.join(x_dir, x_name),
        a_name: os.path.join(a_dir, a_name),
        d_name: os.path.join(d_dir, d_name)
    }
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    for lay_num, lay_name, _, _, _, _ in lay_sorted:
        if lay_name in file_path_map:
            canvas = paste_one_layer(canvas, file_path_map[lay_name], lay_name, lay_sorted)
    save_name = f"{os.path.splitext(y_name)[0]}_{os.path.splitext(x_name)[0]}_{os.path.splitext(a_name)[0]}_{os.path.splitext(d_name)[0]}.tif"
    save_path = os.path.join(out_dir_3, save_name)
    Image.fromarray(canvas).save(save_path)

# 阶段4：y + x + d
def task_stage4(y_name, x_name, d_name, group_key):
    cfg = txt_group_map[group_key]
    cw, ch = cfg["cw"], cfg["ch"]
    lay_sorted = cfg["layers"]
    file_path_map = {
        y_name: os.path.join(y_dir, y_name),
        x_name: os.path.join(x_dir, x_name),
        d_name: os.path.join(d_dir, d_name)
    }
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    for lay_num, lay_name, _, _, _, _ in lay_sorted:
        if lay_name in file_path_map:
            canvas = paste_one_layer(canvas, file_path_map[lay_name], lay_name, lay_sorted)
    save_name = f"{os.path.splitext(y_name)[0]}_{os.path.splitext(x_name)[0]}_{os.path.splitext(d_name)[0]}.tif"
    save_path = os.path.join(out_dir_4, save_name)
    Image.fromarray(canvas).save(save_path)

# TIF转PNG导出
def task_export_png(tif_path, save_dir):
    img = Image.open(tif_path).convert("RGBA")
    name = os.path.splitext(os.path.basename(tif_path))[0] + ".png"
    img.save(os.path.join(save_dir, name), format="PNG")

def fast_export(src_folder, suffix_tag):
    tasks = []
    if not os.path.exists(src_folder):
        return
    for fname in os.listdir(src_folder):
        if not fname.endswith(".tif"):
            continue
        gk = get_group_key(fname)
        if not gk:
            continue
        save_dir = os.path.join(output_dir, f"{gk}_{suffix_tag}")
        os.makedirs(save_dir, exist_ok=True)
        tasks.append((os.path.join(src_folder, fname), save_dir))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as exe:
        for p, d in tasks:
            exe.submit(task_export_png, p, d)

# ================= 主程序执行 =================
if __name__ == "__main__":
    # 阶段1 Y+X
    print("=== 阶段1：Y + X 合成 ===")
    s1_tasks = []
    for yf in y_list:
        gk = get_group_key(yf)
        if not gk or gk not in txt_group_map:
            continue
        match_x = [xf for xf in x_list if get_group_key(xf) == gk]
        for xf in match_x:
            s1_tasks.append((yf, xf, gk))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as exec1:
        for args in s1_tasks:
            exec1.submit(task_stage1, *args)
    print("阶段1 完成\n")

    # 阶段2 Y+X+A
    print("=== 阶段2：Y + X + A 合成 ===")
    s2_tasks = []
    for yf in y_list:
        gk = get_group_key(yf)
        if not gk or gk not in txt_group_map:
            continue
        match_x = [xf for xf in x_list if get_group_key(xf) == gk]
        match_a = [af for af in a_list if get_group_key(af) == gk]
        for xf in match_x:
            for af in match_a:
                s2_tasks.append((yf, xf, af, gk))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as exec2:
        for args in s2_tasks:
            exec2.submit(task_stage2, *args)
    print("阶段2 完成\n")

    # 阶段3 Y+X+A+D
    print("=== 阶段3：Y + X + A + D 合成 ===")
    s3_tasks = []
    for yf in y_list:
        gk = get_group_key(yf)
        if not gk or gk not in txt_group_map:
            continue
        match_x = [xf for xf in x_list if get_group_key(xf) == gk]
        match_a = [af for af in a_list if get_group_key(af) == gk]
        match_d = [df for df in d_list if get_group_key(df) == gk]
        if not match_d:
            continue
        for xf in match_x:
            for af in match_a:
                for df in match_d:
                    s3_tasks.append((yf, xf, af, df, gk))
    if s3_tasks:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as exec3:
            for args in s3_tasks:
                exec3.submit(task_stage3, *args)
        print("阶段3 完成\n")
    else:
        print("无口罩D素材，跳过阶段3\n")

    # 阶段4 Y+X+D
    print("=== 阶段4：Y + X + D 合成 ===")
    s4_tasks = []
    for yf in y_list:
        gk = get_group_key(yf)
        if not gk or gk not in txt_group_map:
            continue
        match_x = [xf for xf in x_list if get_group_key(xf) == gk]
        match_d = [df for df in d_list if get_group_key(df) == gk]
        if not match_d:
            continue
        for xf in match_x:
            for df in match_d:
                s4_tasks.append((yf, xf, df, gk))
    if s4_tasks:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as exec4:
            for args in s4_tasks:
                exec4.submit(task_stage4, *args)
        print("阶段4 完成\n")
    else:
        print("无口罩D素材，跳过阶段4\n")

    # 批量导出PNG
    print("=== 开始导出透明PNG ===")
    fast_export(out_dir_1, "I")
    fast_export(out_dir_2, "II")
    fast_export(out_dir_3, "III")
    fast_export(out_dir_4, "IIII")

    print("✅ 全部流程执行完毕")
    print("分组规则：ST任意数字_任意字符+PNAP+ 自动同组")
    print("叠图规则：严格按TXT图层编号 小在下 大在上")