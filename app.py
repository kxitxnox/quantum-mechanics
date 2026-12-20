
import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="Quantum Particle Lab",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ Quantum Particle Lab")
st.caption("구형 무한 퍼텐셜 우물 속 전자의 양자역학적 확률 분포 분석")

# -----------------------------
# 1. 기본 설정
# -----------------------------

st.sidebar.header("시뮬레이션 설정")

R = st.sidebar.slider(
    "구형 공간의 반지름 R",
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

st.sidebar.info(
    "현재 모델은 구면대칭 l=0 상태를 계산합니다."
)

# -----------------------------
# 2. 슈뢰딩거 방정식의 해
# -----------------------------

# 구형 무한 퍼텐셜 우물
# 내부: V(r) = 0
# 외부: V(r) = 무한대

r = np.linspace(0.0001, R, 500)

# 정규화된 파동함수
psi = (
    1 / np.sqrt(2 * np.pi * R)
) * np.sin(n * np.pi * r / R) / r

# 확률 밀도
probability_density = np.abs(psi) ** 2

# 반지름별 확률 분포
radial_probability = (
    4 * np.pi * r**2 * probability_density
)

# 에너지 비율
energy_ratios = np.array([i**2 for i in range(1, 6)])

# -----------------------------
# 3. 기본 정보
# -----------------------------

st.header("1. 시뮬레이션 정보")

col1, col2, col3 = st.columns(3)

col1.metric("구형 공간 반지름", f"{R:.1f}")
col2.metric("선택한 양자 상태", f"n = {n}")
col3.metric("에너지 비율", f"{n**2} E₁")

st.markdown(
    """
    구형 공간 내부에서는 전자가 존재할 수 있지만,
    벽 바깥으로는 나갈 수 없다고 가정합니다.
    """
)

st.latex(
    r"""
    V(r)=
    \begin{cases}
    0 & (r<R)\\
    \infty & (r\geq R)
    \end{cases}
    """
)

# -----------------------------
# 4. 파동함수
# -----------------------------

st.header("2. 파동함수")

fig1 = go.Figure()

fig1.add_trace(
    go.Scatter(
        x=r,
        y=psi,
        mode="lines",
        name="파동함수 ψ(r)"
    )
)

fig1.update_layout(
    xaxis_title="반지름 r",
    yaxis_title="파동함수 ψ(r)",
    title=f"파동함수 (n={n})",
    template="plotly_white"
)

st.plotly_chart(fig1, use_container_width=True, key="wavefunction")

# -----------------------------
# 5. 위치별 확률 밀도
# -----------------------------

st.header("3. 위치별 확률 밀도")

fig2 = go.Figure()

fig2.add_trace(
    go.Scatter(
        x=r,
        y=probability_density,
        mode="lines",
        fill="tozeroy",
        name="|ψ(r)|²"
    )
)

fig2.update_layout(
    xaxis_title="반지름 r",
    yaxis_title="확률 밀도 |ψ(r)|²",
    title="전자가 특정 위치에 존재할 확률 밀도",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True, key="density")

# -----------------------------
# 6. 반지름별 확률 분포
# -----------------------------

st.header("4. 반지름별 확률 분포")

fig3 = go.Figure()

fig3.add_trace(
    go.Scatter(
        x=r,
        y=radial_probability,
        mode="lines",
        fill="tozeroy",
        name="4πr²|ψ(r)|²"
    )
)

max_index = np.argmax(radial_probability)

fig3.add_trace(
    go.Scatter(
        x=[r[max_index]],
        y=[radial_probability[max_index]],
        mode="markers",
        marker=dict(size=10),
        name="확률이 가장 높은 반지름"
    )
)

fig3.update_layout(
    xaxis_title="반지름 r",
    yaxis_title="반지름별 확률 분포",
    title="반지름에 따른 전자의 존재 확률",
    template="plotly_white"
)

st.plotly_chart(fig3, use_container_width=True, key="radial_probability")

st.write(
    f"반지름별 확률이 가장 높은 위치: r = {r[max_index]:.3f}"
)

# -----------------------------
# 7. 2차원 확률 분포
# -----------------------------

st.header("5. 2차원 확률 분포")

grid_size = 100

x = np.linspace(-R, R, grid_size)
y = np.linspace(-R, R, grid_size)

X, Y = np.meshgrid(x, y)

distance = np.sqrt(X**2 + Y**2)

safe_distance = np.where(distance < 0.0001, 0.0001, distance)

psi_2d = (
    1 / np.sqrt(2 * np.pi * R)
) * np.sin(n * np.pi * safe_distance / R) / safe_distance

density_2d = np.abs(psi_2d) ** 2

density_2d[distance >= R] = np.nan

# 중심부의 극한값 처리
center_density = (
    n**2 * np.pi
) / (2 * R**3)

density_2d[distance < 0.0001] = center_density

fig4 = go.Figure(
    data=go.Heatmap(
        x=x,
        y=y,
        z=density_2d,
        colorscale="Viridis",
        colorbar=dict(title="확률 밀도")
    )
)

fig4.update_layout(
    title="구형 공간의 XY 단면 확률 밀도",
    xaxis_title="X",
    yaxis_title="Y",
    yaxis=dict(scaleanchor="x", scaleratio=1),
    template="plotly_white"
)

st.plotly_chart(fig4, use_container_width=True, key="heatmap")

# -----------------------------
# 8. 3차원 확률 분포
# -----------------------------

st.header("6. 3차원 확률 분포")

grid_3d = np.linspace(-R, R, 35)

X3, Y3, Z3 = np.meshgrid(
    grid_3d,
    grid_3d,
    grid_3d,
    indexing="ij"
)

distance_3d = np.sqrt(X3**2 + Y3**2)

safe_distance_3d = np.where(
    distance_3d < 0.0001,
    0.0001,
    distance_3d
)

psi_3d = (
    1 / np.sqrt(2 * np.pi * R)
) * np.sin(n * np.pi * safe_distance_3d / R) / safe_distance_3d

density_3d = np.abs(psi_3d) ** 2

center_density = (
    n**2 * np.pi
) / (2 * R**3)

density_3d[distance_3d < 0.0001] = center_density
density_3d[distance_3d >= R] = 0

fig5 = go.Figure(
    data=go.Isosurface(
        x=X3.flatten(),
        y=Y3.flatten(),
        z=Z3.flatten(),
        value=density_3d.flatten(),
        isomin=density_3d.max() * 0.15,
        isomax=density_3d.max() * 0.8,
        surface_count=4,
        opacity=0.5,
        caps=dict(
            x_show=False,
            y_show=False,
            z_show=False
        ),
        colorscale="Viridis"
    )
)

fig5.update_layout(
    title="전자의 3차원 확률 밀도",
    scene=dict(
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Z",
        aspectmode="cube"
    )
)

st.plotly_chart(fig5, use_container_width=True, key="3d_density")

# -----------------------------
# 9. 에너지 준위 비교
# -----------------------------

st.header("7. 에너지 준위 비교")

energy_fig = go.Figure()

energy_fig.add_trace(
    go.Bar(
        x=["n=1", "n=2", "n=3", "n=4", "n=5"],
        y=energy_ratios,
        text=energy_ratios,
        textposition="outside",
        name="에너지 비율"
    )
)

energy_fig.add_trace(
    go.Bar(
        x=[f"n={n}"],
        y=[n**2],
        name="현재 선택한 상태",
        marker=dict(color="orange")
    )
)

energy_fig.update_layout(
    title="양자 상태에 따른 에너지 준위",
    xaxis_title="양자 상태",
    yaxis_title="E / E₁",
    template="plotly_white",
    barmode="overlay"
)

st.plotly_chart(energy_fig, use_container_width=True, key="energy")

# -----------------------------
# 10. 수학적 설명
# -----------------------------

st.header("8. 적용한 양자역학 원리")

st.markdown(
    """
    이 시뮬레이션은 구형 무한 퍼텐셜 우물의
    슈뢰딩거 방정식을 이용합니다.

    전자의 파동함수는 다음과 같습니다.
    """
)

st.latex(
    r"""
    \psi_n(r)=
    \frac{1}{\sqrt{2\pi R}}
    \frac{\sin(n\pi r/R)}{r}
    """
)

st.markdown("위치별 확률 밀도는 다음과 같습니다.")

st.latex(
    r"""
    P(r)=|\psi_n(r)|^2
    """
)

st.markdown("반지름별 확률 분포는 다음과 같습니다.")

st.latex(
    r"""
    P_{\mathrm{radial}}(r)
    =4\pi r^2|\psi_n(r)|^2
    """
)

st.markdown(
    """
    **주의:** 이 모델은 구면대칭인 l=0 상태만 계산합니다.
    따라서 가능한 모든 양자 상태를 표현하는 모델은 아닙니다.
    """
)

st.divider()

st.caption(
    "Quantum Particle Lab | 구형 무한 퍼텐셜 우물 양자역학 시뮬레이션"
)
