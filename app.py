
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ==========================================
# 1. 페이지 설정
# ==========================================

st.set_page_config(
    page_title="Quantum Particle Lab",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ Quantum Particle Lab")
st.write("구형 무한 퍼텐셜 우물 안에서 전자의 양자역학적 확률 분포를 탐구합니다.")

st.divider()

# ==========================================
# 2. 시뮬레이션 설정
# ==========================================

st.sidebar.header("시뮬레이션 설정")

R = st.sidebar.slider(
    "구의 반지름 R",
    min_value=1.0,
    max_value=10.0,
    value=5.0,
    step=0.5
)

n = st.sidebar.selectbox(
    "양자 상태 n",
    options=[1, 2, 3, 4, 5],
    index=0
)

st.sidebar.write("현재 양자 상태:", n)

# ==========================================
# 3. 파동함수 및 확률 계산
# ==========================================

r = np.linspace(0, R, 400)

psi = np.zeros_like(r)

psi[0] = n * np.pi / (R * np.sqrt(2 * np.pi * R))

psi[1:] = (
    1 / np.sqrt(2 * np.pi * R)
    * np.sin(n * np.pi * r[1:] / R)
    / r[1:]
)

probability_density = np.abs(psi) ** 2

radial_probability = (
    4 * np.pi * r**2 * probability_density
)

energy_ratios = np.array([1, 4, 9, 16, 25])

# ==========================================
# 4. 시뮬레이션 정보
# ==========================================

st.header("1. 시뮬레이션 정보")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("구의 반지름 R", R)

with col2:
    st.metric("양자 상태 n", n)

with col3:
    st.metric("에너지 비율", n**2)

st.latex(
    r"V(r)=\begin{cases}"
    r"0 & (r<R)\\"
    r"\infty & (r\geq R)"
    r"\end{cases}"
)

st.write(
    "구 내부의 퍼텐셜 에너지는 0이며, "
    "구 외부에는 무한대의 퍼텐셜 장벽이 존재한다고 가정합니다."
)

# ==========================================
# 5. 위치별 확률 밀도
# ==========================================

st.divider()
st.header("2. 위치별 확률 밀도")

st.latex(r"P(r)=|\psi_n(r)|^2")

fig1 = go.Figure()

fig1.add_trace(
    go.Scatter(
        x=r,
        y=probability_density,
        mode="lines",
        name="확률 밀도"
    )
)

fig1.update_layout(
    title=f"위치별 확률 밀도 (n={n})",
    xaxis_title="중심으로부터의 거리 r",
    yaxis_title="확률 밀도",
    template="plotly_white"
)

st.plotly_chart(fig1, use_container_width=True)

st.write(
    "파동함수의 절댓값을 제곱하여 각 위치에서 "
    "전자를 발견할 확률 밀도를 계산합니다."
)

# ==========================================
# 6. 반지름별 확률 분포
# ==========================================

st.divider()
st.header("3. 반지름별 확률 분포")

st.latex(
    r"P_{\mathrm{radial}}(r)"
    r"=4\pi r^2|\psi_n(r)|^2"
)

fig2 = go.Figure()

fig2.add_trace(
    go.Scatter(
        x=r,
        y=radial_probability,
        mode="lines",
        name="반지름별 확률 분포"
    )
)

fig2.update_layout(
    title=f"반지름별 확률 분포 (n={n})",
    xaxis_title="중심으로부터의 거리 r",
    yaxis_title="반지름별 확률 밀도",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

st.write(
    "중심으로부터 거리 r인 구면 껍질 전체에서 "
    "전자를 발견할 확률 분포를 나타냅니다."
)

# ==========================================
# 7. 2차원 확률 분포
# ==========================================

st.divider()
st.header("4. 2차원 확률 분포")

axis = np.linspace(-R, R, 200)

X, Y = np.meshgrid(axis, axis)

radius_2d = np.sqrt(X**2 + Y**2)

density_2d = np.zeros_like(radius_2d)

inside = radius_2d < R
radius_inside = radius_2d[inside]

psi_2d = np.zeros_like(radius_inside)

center = radius_inside == 0

psi_2d[center] = (
    n * np.pi / (R * np.sqrt(2 * np.pi * R))
)

nonzero = ~center

psi_2d[nonzero] = (
    1 / np.sqrt(2 * np.pi * R)
    * np.sin(n * np.pi * radius_inside[nonzero] / R)
    / radius_inside[nonzero]
)

density_2d[inside] = np.abs(psi_2d) ** 2

fig3 = go.Figure(
    data=go.Heatmap(
        x=axis,
        y=axis,
        z=density_2d,
        colorscale="Viridis",
        colorbar=dict(title="확률 밀도")
    )
)

fig3.update_layout(
    title=f"2차원 확률 분포 (n={n})",
    xaxis_title="x",
    yaxis_title="y",
    template="plotly_white",
    yaxis=dict(scaleanchor="x", scaleratio=1)
)

st.plotly_chart(fig3, use_container_width=True)

st.write(
    "구의 중심을 지나는 단면에서 전자의 "
    "확률 밀도를 색으로 표현합니다."
)

# ==========================================
# 8. 3차원 확률 분포
# ==========================================

st.divider()
st.header("5. 3차원 확률 분포")

axis_3d = np.linspace(-R, R, 55)

X3, Y3, Z3 = np.meshgrid(
    axis_3d,
    axis_3d,
    axis_3d,
    indexing="ij"
)

radius_3d = np.sqrt(
    X3**2 + Y3**2 + Z3**2
)

density_3d = np.zeros_like(radius_3d)

inside_3d = radius_3d < R
r_inside = radius_3d[inside_3d]

psi_3d = np.zeros_like(r_inside)

center_3d = r_inside == 0

psi_3d[center_3d] = (
    n * np.pi / (R * np.sqrt(2 * np.pi * R))
)

nonzero_3d = ~center_3d

psi_3d[nonzero_3d] = (
    1 / np.sqrt(2 * np.pi * R)
    * np.sin(n * np.pi * r_inside[nonzero_3d] / R)
    / r_inside[nonzero_3d]
)

density_3d[inside_3d] = np.abs(psi_3d) ** 2

# 반투명 3D 그래프

fig4 = go.Figure(
    data=go.Isosurface(
        x=X3.ravel(),
        y=Y3.ravel(),
        z=Z3.ravel(),
        value=density_3d.ravel(),

        # 표시할 확률 밀도 범위
        isomin=density_3d.max() * 0.05,
        isomax=density_3d.max() * 0.95,

        # 내부 층을 더 세밀하게 표시
        surface_count=8,

        # 핵심: 투명도 설정
        opacity=0.20,

        # 높은 확률 밀도는 노란색으로 표시
        colorscale="Viridis",

        caps=dict(
            x_show=False,
            y_show=False,
            z_show=False
        ),

        colorbar=dict(title="확률 밀도")
    )
)

fig4.update_layout(
    title=f"3차원 확률 분포 (n={n})",
    scene=dict(
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Z",
        aspectmode="cube",
        xaxis=dict(range=[-R, R]),
        yaxis=dict(range=[-R, R]),
        zaxis=dict(range=[-R, R])
    ),
    template="plotly_white"
)

st.plotly_chart(fig4, use_container_width=True)

st.write(
    "구형 공간 전체에서 전자의 확률 밀도를 "
    "반투명한 입체 구조로 시각화합니다."
)

# ==========================================
# 9. 에너지 준위 비교
# ==========================================

st.divider()
st.header("6. 에너지 준위 비교")

st.latex(
    r"E_n=\frac{\hbar^2\pi^2n^2}{2mR^2}"
)

st.latex(
    r"\frac{E_n}{E_1}=n^2"
)

fig5 = go.Figure()

fig5.add_trace(
    go.Bar(
        x=["n=1", "n=2", "n=3", "n=4", "n=5"],
        y=energy_ratios,
        text=energy_ratios,
        textposition="auto",
        name="에너지 비율"
    )
)

fig5.update_layout(
    title="양자 상태에 따른 에너지 준위",
    xaxis_title="양자 상태 n",
    yaxis_title="Eₙ / E₁",
    template="plotly_white"
)

st.plotly_chart(fig5, use_container_width=True)

st.write(
    "양자 상태가 높아질수록 에너지가 n²에 비례하여 증가합니다."
)

# ==========================================
# 마무리
# ==========================================

st.divider()

st.caption(
    "Quantum Particle Lab | 구형 무한 퍼텐셜 우물의 양자역학적 확률 분포 시뮬레이션"
)
