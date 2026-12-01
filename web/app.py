import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import streamlit as st

from fmnn_model import (
    FEATURE_COLS,
    AcademicWarningPipeline,
    get_or_train_pipeline,
    get_project_root,
    load_benchmarks,
    load_cleaned_dataset,
)

st.set_page_config(
    page_title="Hệ thống Cảnh báo Học vụ — FMNN 2 Tầng",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM CSS — ACADEMIC DASHBOARD STYLING
# ==============================================================================
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .hero-box {
        background: linear-gradient(135deg, #16325C 0%, #24528C 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.4rem;
        box-shadow: 0 4px 14px rgba(22, 50, 92, 0.16);
    }
    .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0 0 0.35rem 0; }
    .hero-sub { font-size: 0.96rem; opacity: 0.92; margin: 0; }
    .result-card-warn {
        background: #FDF2F2;
        border-left: 6px solid #C0392B;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        color: #7B1E1E;
    }
    .result-card-safe {
        background: #EEF9F2;
        border-left: 6px solid #1E8449;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        color: #145A32;
    }
    .rule-box {
        background: #F6F8FA;
        border: 1px solid #D0D7DE;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.88rem;
        line-height: 1.55;
        color: #1F2328;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }
    .kpi-label { font-size: 0.82rem; color: #475569; margin-bottom: 0.25rem; }
    .kpi-value { font-size: 1.45rem; font-weight: 700; color: #0F172A; }
    </style>
    """,
    unsafe_allow_html=True,
)


PROJECT_ROOT = get_project_root()


@st.cache_resource(show_spinner="Đang nạp mô hình Mạng Nơ-ron Mờ FMNN 2 tầng...")
def load_pipeline_cached() -> AcademicWarningPipeline:
    return get_or_train_pipeline(PROJECT_ROOT, force_retrain=False)


@st.cache_data(show_spinner=False)
def load_dataset_cached() -> pd.DataFrame:
    return load_cleaned_dataset(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def load_benchmarks_cached() -> pd.DataFrame:
    return load_benchmarks(PROJECT_ROOT)


pipeline = load_pipeline_cached()
df_all = load_dataset_cached()
df_bench = load_benchmarks_cached()

# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎓 FMN_EduWarning")
    st.caption("Nghiên cứu khoa học: Ứng dụng Mạng Nơ-ron Mờ Fuzzy Min-Max (FMNN 2 tầng) trong Cảnh báo học vụ sinh viên.")
    st.divider()

    st.markdown("#### ⚙️ Tham số mô hình đang chạy")
    st.write(f"- **Stage 1 (Học lực)**: `θ = {pipeline.theta_hl}`, `γ = {pipeline.gamma_hl}`")
    st.write(f"- **Stage 2 (Cảnh báo)**: `θ = {pipeline.theta_cb}`, `γ = {pipeline.gamma_cb}`")
    st.write(f"- **Siêu hộp mờ Stage 1**: `{len(pipeline.model_hocluc.hyperboxes)}` boxes")
    st.write(f"- **Siêu hộp mờ Stage 2**: `{len(pipeline.model_canhbao.hyperboxes)}` boxes")
    st.divider()

    st.markdown("#### 📂 Tập dữ liệu nghiên cứu")
    n_train = int((df_all['split'] == 'train').sum())
    n_test = int((df_all['split'] == 'test').sum())
    st.write(f"- Tổng bản ghi sạch: **{len(df_all):,}**")
    st.write(f"- Tập Train (80%): **{n_train:,}**")
    st.write(f"- Tập Test (20%): **{n_test:,}**")
    st.write(f"- Tỷ lệ Cảnh báo: **{df_all['Cảnh báo'].mean() * 100:.2f}%**")
    st.divider()

    if st.button("🔄 Huấn luyện lại mô hình FMNN", width="stretch"):
        with st.spinner("Đang huấn luyện lại FMNN trên 19,970 mẫu Train..."):
            get_or_train_pipeline(PROJECT_ROOT, force_retrain=True)
            st.cache_resource.clear()
        st.success("Đã huấn luyện lại và cập nhật cache!")
        st.rerun()

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🎓 Hệ Thống Dự Báo & Cảnh Báo Học Vụ Sinh Viên (FMNN 2 Tầng)</div>
        <p class="hero-sub">
            Mô hình Mạng Nơ-ron Mờ <b>Fuzzy Min-Max Neural Network</b> giải thích được (Explainable AI):
            Tầng 1 phân loại Học lực (6 mức) → Tầng 2 phát hiện nguy cơ Cảnh báo học vụ & trích xuất luật <code>NẾU ... THÌ ...</code>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_eda, tab_bench = st.tabs([
    "🎯 Dự đoán cá nhân & Giải thích AI",
    "📂 Dự đoán hàng loạt (CSV)",
    "📊 Dữ liệu & Tra cứu Luật mờ",
    "🏆 So sánh các mô hình",
])

# ==============================================================================
# TAB 1: DỰ ĐOÁN CÁ NHÂN & EXPLAINABLE AI
# ==============================================================================
with tab_single:
    st.subheader("Nhập kết quả học tập của sinh viên")

    # Preset mẫu thử nhanh
    presets = {
        "Sinh viên Khá / An toàn": dict(tbc_hk=3.15, tbc_tl=2.92, tc_dat=78, tc_f=0, ky_xet=4),
        "Sinh viên Yếu / Nguy cơ Cảnh báo": dict(tbc_hk=0.72, tbc_tl=1.45, tc_dat=32, tc_f=9, ky_xet=3),
        "Sinh viên Kỳ 1 rớt nhiều môn": dict(tbc_hk=0.65, tbc_tl=0.65, tc_dat=5, tc_f=11, ky_xet=1),
        "Sinh viên Bảo lưu (TBC HK=0, TC F=0)": dict(tbc_hk=0.00, tbc_tl=2.85, tc_dat=64, tc_f=0, ky_xet=5),
    }

    if "input_vals" not in st.session_state:
        st.session_state.input_vals = presets["Sinh viên Yếu / Nguy cơ Cảnh báo"].copy()

    st.caption("Chọn nhanh hồ sơ mẫu để kiểm thử:")
    p_cols = st.columns(len(presets))
    for col, (p_label, p_val) in zip(p_cols, presets.items()):
        if col.button(p_label, width="stretch"):
            st.session_state.input_vals = p_val.copy()

    vals = st.session_state.input_vals
    with st.form("single_student_form"):
        c1, c2, c3, c4, c5 = st.columns(5)
        tbc_hk = c1.number_input("TBC Học kỳ (0 - 4)", min_value=0.0, max_value=4.0, value=float(vals["tbc_hk"]), step=0.05, format="%.2f")
        tbc_tl = c2.number_input("TBC Tích lũy (0 - 4)", min_value=0.0, max_value=4.0, value=float(vals["tbc_tl"]), step=0.05, format="%.2f")
        tc_dat = c3.number_input("Số TC Đạt", min_value=0, max_value=200, value=int(vals["tc_dat"]), step=1)
        tc_f = c4.number_input("Số TC F (rớt kỳ xét)", min_value=0, max_value=40, value=int(vals["tc_f"]), step=1)
        ky_xet = c5.selectbox("Kỳ xét", options=[1, 2, 3, 4, 5, 6, 7], index=int(vals["ky_xet"]) - 1)

        use_fallback = st.checkbox("Kích hoạt luật dự phòng quy chế đào tạo (Rule Fallback)", value=True)
        submitted = st.form_submit_button("🔍 Phân tích & Dự báo Cảnh báo học vụ", type="primary", width="stretch")

    st.session_state.input_vals = dict(tbc_hk=tbc_hk, tbc_tl=tbc_tl, tc_dat=tc_dat, tc_f=tc_f, ky_xet=ky_xet)
    res = pipeline.predict_student(tbc_hk, tbc_tl, tc_dat, tc_f, ky_xet, use_rule_fallback=use_fallback)

    st.markdown("---")
    r_col1, r_col2 = st.columns([1.15, 1.0])

    with r_col1:
        if res["is_warning"] == 1:
            st.markdown(
                f"""
                <div class="result-card-warn">
                    <h3 style="margin:0 0 0.4rem 0;">⚠️ KẾT LUẬN: CẢNH BÁO HỌC VỤ</h3>
                    <p style="margin:0;">Sinh viên có nguy cơ học tập cao cần Cố vấn học tập liên hệ can thiệp sớm.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            extra_note = (
                "Hệ thống nhận diện mẫu hồ sơ tạm nghỉ/bảo lưu (TBC HK = 0, Số TC F = 0, đã có tín chỉ tích lũy)."
                if res["is_deferred_leave"]
                else "Kết quả học tập nằm trong ngưỡng an toàn, chưa có dấu hiệu bị cảnh báo học vụ."
            )
            st.markdown(
                f"""
                <div class="result-card-safe">
                    <h3 style="margin:0 0 0.4rem 0;">✅ KẾT LUẬN: BÌNH THƯỜNG (KHÔNG CẢNH BÁO)</h3>
                    <p style="margin:0;">{extra_note}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Khuyến nghị cho Cố vấn học tập")
        if res["is_warning"] == 1:
            st.warning(
                "- Gửi thông báo cảnh báo sớm đến sinh viên và gia đình (nếu thuộc diện cảnh báo mức 2).\n"
                "- Hẹn lịch trao đổi trực tiếp để rà soát các học phần bị điểm F và điều chỉnh khối lượng đăng ký tín chỉ kỳ tới.\n"
                "- Đề xuất kế hoạch học cải thiện các môn tiên quyết nhằm nâng TBC Tích lũy."
            )
        elif res["pred_hocluc_code"] <= 2 and not res["is_deferred_leave"]:
            st.info(
                "- Sinh viên đang ở ngưỡng Học lực Yếu/Kém dù chưa bị cảnh báo kỳ này.\n"
                "- Nên đưa vào danh sách theo dõi sát trong học kỳ kế tiếp."
            )
        else:
            st.success("- Tiếp tục duy trì tiến độ học tập hiện tại.")

    with r_col2:
        m1, m2 = st.columns(2)
        m1.metric(
            label="Stage 1: Xếp loại Học lực",
            value=f"{res['pred_hocluc_name']} (Mức {res['pred_hocluc_code']})",
            delta=f"Độ khớp mờ: {res['hocluc_membership'] * 100:.1f}%",
        )
        cb_delta = (
            f"Độ khớp mờ: {res['canhbao_membership'] * 100:.1f}%"
            if res["canhbao_membership"] is not None
            else "Chưa cần kích hoạt Stage 2"
        )
        m2.metric(
            label="Stage 2: Bộ lọc Cảnh báo FMNN",
            value="Cảnh báo (1)" if res["is_warning_fmnn"] == 1 else "Bình thường (0)",
            delta=cb_delta,
        )

    st.markdown("#### 🔎 Giải thích quyết định của Mô hình Hộp trắng (Explainable AI)")
    st.markdown("**Luật Siêu hộp mờ Stage 1 (Phân loại Học lực):**")
    st.markdown(f'<div class="rule-box">{res["hocluc_rule"]}</div>', unsafe_allow_html=True)

    if res["stage2_activated"] and res["canhbao_rule"]:
        st.markdown("**Luật Siêu hộp mờ Stage 2 (Dự báo Cảnh báo học vụ):**")
        st.markdown(f'<div class="rule-box">{res["canhbao_rule"]}</div>', unsafe_allow_html=True)
    else:
        st.caption("ℹ️ Vì Học lực dự đoán ở Stage 1 thuộc nhóm từ Trung bình trở lên (mức >= 3), bộ mờ Stage 2 không cần kích hoạt.")

    if res["rule_reasons"]:
        st.markdown("**Điều kiện quy chế dự phòng (Rule Fallback) được kích hoạt:**")
        for reason in res["rule_reasons"]:
            st.write(f"- {reason}")

# ==============================================================================
# TAB 2: DỰ ĐOÁN HÀNG LOẠT THEO FILE CSV
# ==============================================================================
with tab_batch:
    st.subheader("Tải lên danh sách sinh viên (.csv) để sàng lọc hàng loạt")
    st.write(
        f"File CSV cần có tối thiểu 5 cột đặc trưng: `{'`, `'.join(FEATURE_COLS)}` "
        "(các cột thông tin khác như `MSSV`, `Họ tên`, `Ngành`, `Khóa` sẽ được giữ nguyên trong file kết quả)."
    )

    # Tạo file CSV mẫu từ 20 sinh viên thật trong tập Test (gồm cả nhóm cảnh báo & bình thường)
    df_test_sample = pd.concat([
        df_all[(df_all['split'] == 'test') & (df_all['Cảnh báo'] == 1)].head(8),
        df_all[(df_all['split'] == 'test') & (df_all['Cảnh báo'] == 0)].head(12),
    ], ignore_index=True)[['Ngành', 'Khóa'] + FEATURE_COLS]

    st.download_button(
        label="⬇️ Tải file CSV mẫu (20 sinh viên thử nghiệm)",
        data=df_test_sample.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig'),
        file_name="mau_danh_sach_sinh_vien.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Chọn file CSV danh sách sinh viên", type=["csv"])
    batch_fallback = st.checkbox("Áp dụng luật dự phòng quy chế (Rule Fallback) cho dữ liệu hàng loạt", value=True)

    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            df_up.columns = df_up.columns.str.strip()
            missing_cols = [c for c in FEATURE_COLS if c not in df_up.columns]
            if missing_cols:
                st.error(f"File CSV thiếu các cột bắt buộc: {', '.join(missing_cols)}")
            else:
                df_proc = df_up.copy()
                for c in FEATURE_COLS:
                    df_proc[c] = pd.to_numeric(df_proc[c], errors='coerce')
                n_invalid = int(df_proc[FEATURE_COLS].isna().any(axis=1).sum())
                if n_invalid > 0:
                    st.warning(f"Phát hiện {n_invalid} dòng chứa giá trị trống/không hợp lệ ở 5 cột đặc trưng và đã tự động bỏ qua.")
                df_proc = df_proc.dropna(subset=FEATURE_COLS).reset_index(drop=True)

                X_batch = df_proc[FEATURE_COLS].values.astype(float)
                with st.spinner(f"Đang dự đoán cho {len(X_batch):,} sinh viên bằng FMNN 2 tầng..."):
                    pred_hl, pred_cb = pipeline.predict_batch(X_batch, use_rule_fallback=batch_fallback)

                df_proc["Học lực dự đoán"] = [AcademicWarningPipeline.CLASS_MAPPING[int(h)] for h in pred_hl]
                df_proc["Mã học lực"] = pred_hl
                df_proc["Cảnh báo dự đoán"] = [AcademicWarningPipeline.WARNING_MAPPING[int(c)] for c in pred_cb]
                df_proc["Mã cảnh báo"] = pred_cb

                n_total = len(df_proc)
                n_warn = int((pred_cb == 1).sum())
                pct_warn = (n_warn / n_total * 100.0) if n_total > 0 else 0.0

                k1, k2, k3 = st.columns(3)
                k1.metric("Tổng số sinh viên đã xét", f"{n_total:,}")
                k2.metric("Số sinh viên bị Cảnh báo", f"{n_warn:,}", delta=f"{pct_warn:.2f}%", delta_color="inverse")
                k3.metric("Số sinh viên Bình thường", f"{n_total - n_warn:,}")

                only_warn = st.checkbox("Chỉ hiển thị danh sách sinh viên có nguy cơ Cảnh báo", value=False)
                df_view = df_proc[df_proc["Mã cảnh báo"] == 1] if only_warn else df_proc

                st.dataframe(df_view, width="stretch", height=380)

                st.download_button(
                    label="💾 Tải xuống file kết quả dự đoán (CSV chuẩn Excel)",
                    data=df_proc.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig'),
                    file_name="ket_qua_du_bao_canh_bao_fmnn.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as exc:
            st.error(f"Lỗi khi đọc hoặc xử lý file CSV: {exc}")

# ==============================================================================
# TAB 3: TỔNG QUAN DỮ LIỆU & TRA CỨU LUẬT MỜ HYPERBOX
# ==============================================================================
with tab_eda:
    st.subheader("Thống kê dữ liệu thực nghiệm theo Ngành & Kỳ xét")
    f_col1, f_col2 = st.columns(2)
    nganh_list = ["Tất cả ngành"] + sorted(df_all['Ngành'].dropna().unique().tolist())
    sel_nganh = f_col1.selectbox("Lọc theo Ngành đào tạo", nganh_list)
    ky_list = ["Tất cả học kỳ"] + sorted(df_all['Kỳ xét'].unique().tolist())
    sel_ky = f_col2.selectbox("Lọc theo Kỳ xét", ky_list)

    df_filt = df_all.copy()
    if sel_nganh != "Tất cả ngành":
        df_filt = df_filt[df_filt['Ngành'] == sel_nganh]
    if sel_ky != "Tất cả học kỳ":
        df_filt = df_filt[df_filt['Kỳ xét'] == sel_ky]

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Số bản ghi đang xem", f"{len(df_filt):,}")
    e2.metric("Tỷ lệ Cảnh báo", f"{df_filt['Cảnh báo'].mean() * 100:.2f}%" if len(df_filt) else "0.00%")
    e3.metric("TBC HK trung bình", f"{df_filt['TBC HK'].mean():.2f}" if len(df_filt) else "-")
    e4.metric("Số TC F trung bình", f"{df_filt['Số TC F'].mean():.2f}" if len(df_filt) else "-")

    st.markdown("#### Top 10 ngành có tỷ lệ Cảnh báo học vụ cao nhất (trên toàn bộ dữ liệu)")
    nganh_stats = (
        df_all.groupby('Ngành', as_index=False)
        .agg(
            So_ban_ghi=('Cảnh báo', 'count'),
            So_canh_bao=('Cảnh báo', 'sum'),
            TBC_HK_TB=('TBC HK', 'mean'),
        )
    )
    nganh_stats['Tỷ lệ Cảnh báo (%)'] = (nganh_stats['So_canh_bao'] / nganh_stats['So_ban_ghi'] * 100.0).round(2)
    nganh_stats['TBC_HK_TB'] = nganh_stats['TBC_HK_TB'].round(2)
    nganh_stats = nganh_stats.rename(columns={
        'So_ban_ghi': 'Tổng bản ghi',
        'So_canh_bao': 'Số ca Cảnh báo',
        'TBC_HK_TB': 'TBC HK trung bình',
    }).sort_values(by=['Tỷ lệ Cảnh báo (%)', 'Số ca Cảnh báo'], ascending=False)
    st.dataframe(nganh_stats.head(10), width="stretch", hide_index=True)

    st.markdown("#### Biểu đồ khoa học từ quá trình nghiên cứu")
    eda_img = os.path.join(PROJECT_ROOT, 'figures', 'eda_du_lieu.png')
    theta_img = os.path.join(PROJECT_ROOT, 'figures', 'theta_tuning_fmnn.png')
    if os.path.exists(eda_img):
        st.image(eda_img, caption="Phân tích dữ liệu khám phá (EDA) trên 24,963 bản ghi sạch", width="stretch")
    if os.path.exists(theta_img):
        st.image(theta_img, caption="Ảnh hưởng của tham số θ tới F1-Score và số lượng Hyperbox", width="stretch")

    st.markdown("#### 📜 Tra cứu tập Luật mờ (Hyperbox Rules) của mô hình FMNN")
    stage_choice = st.radio(
        "Chọn tầng mô hình muốn xem luật:",
        options=["canhbao", "hocluc"],
        format_func=lambda s: "Stage 2 — Luật dự báo Cảnh báo học tập (83 hộp)" if s == "canhbao" else "Stage 1 — Luật phân loại Học lực (154 hộp)",
        horizontal=True,
    )
    df_rules = pipeline.export_rules_dataframe(stage=stage_choice)
    label_opts = ["Tất cả nhãn"] + sorted(df_rules['Nhãn'].unique().tolist())
    sel_lbl = st.selectbox("Lọc luật theo nhãn kết quả:", label_opts)
    if sel_lbl != "Tất cả nhãn":
        df_rules = df_rules[df_rules['Nhãn'] == sel_lbl]
    st.dataframe(df_rules, width="stretch", hide_index=True, height=340)

# ==============================================================================
# TAB 4: ĐÁNH GIÁ & SO SÁNH MÔ HÌNH (BENCHMARK)
# ==============================================================================
with tab_bench:
    st.subheader("Bảng đối chứng hiệu năng trên Tập Test (4,993 mẫu)")

    if not df_bench.empty:
        pretty_map = {
            'FMNN': 'FMNN 2 tầng (Đề xuất)',
            'MH1': 'Decision Tree (MH1)',
            'MH2': 'Random Forest (MH2)',
            'MH3': 'HistGradientBoosting (MH3)',
            'MH4': 'SVM - RBF (MH4)',
            'MH5': 'MLP Neural Net (MH5)',
        }
        df_show = pd.DataFrame({
            'Mô hình': df_bench['model_id'].map(lambda k: pretty_map.get(k, k)),
            'Accuracy (%)': df_bench['test_accuracy'].round(2),
            'Precision (%)': df_bench['test_precision'].round(2),
            'Recall (%)': df_bench['test_recall'].round(2),
            'F1-Score (%)': df_bench['test_f1'].round(2),
            'Sensitivity (%)': df_bench['test_sensitivity'].round(2),
            'Specificity (%)': df_bench['test_specificity'].round(2),
            'Bỏ sót (FN)': df_bench['test_fn'],
            'Báo giả (FP)': df_bench['test_fp'],
            'Học lực Acc (%)': df_bench['test_hocluc_acc'].round(2),
        })
        st.dataframe(df_show, width="stretch", hide_index=True)

        st.info(
            "**Nhận xét khoa học nổi bật**: Trên cùng 4,993 mẫu kiểm thử, **FMNN 2 tầng** đạt **F1-Score = 97.57%** "
            "và **Sensitivity = 97.83%** (chỉ bỏ sót 2/92 ca cảnh báo — cao hơn Decision Tree, Random Forest, HistGradientBoosting và SVM), "
            "đồng thời giữ được ưu thế **mô hình hộp trắng (Explainable AI)** giúp giải thích từng ca cảnh báo bằng luật `NẾU ... THÌ ...`."
        )
    else:
        st.warning("Chưa tìm thấy file `results/benchmark_*.json`. Hãy chạy các notebook đánh giá trước.")

    cmp_img = os.path.join(PROJECT_ROOT, 'figures', 'so_sanh_mo_hinh.png')
    cm_img = os.path.join(PROJECT_ROOT, 'figures', 'cm_fmnn_test.png')
    if os.path.exists(cmp_img):
        st.image(cmp_img, caption="Biểu đồ so sánh F1-Score và Sensitivity giữa FMNN 2 tầng với 5 mô hình đối chứng", width="stretch")
    if os.path.exists(cm_img):
        st.image(cm_img, caption="Ma trận nhầm lẫn của mô hình FMNN 2 tầng trên Tập Test (N = 4,993)", width="stretch")
