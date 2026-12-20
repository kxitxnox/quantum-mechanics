
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# -----------------------------
# 페이지 설정
# -----------------------------
st.set_page_config(
    page_title="Quantum Particle Lab",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ Quantum Particle Lab")
st.subheader("구형 공간 속 전자의 양자역학적 확률 분포")

st.write(
    "구형 무한 퍼텐셜 우물 안에 있는 전자의 "
    "파동함수와 확률 분포를 시각화하는 시뮬레이터입니다."
)

st.divider()

# -----------------------------
# 사이드바 설정
# -----------------------------
st.sidebar.header("실험 설정")

R = st.sidebar.slider(
    "구형 공간의 반지름 R",
    min_value=1.0,
    max_value=10.0,
    value=5.0,
    step=0.5
)

n = st.sidebar.slider(
    "양자 상태 n",
    min_value=1,
    max_value=5,
    value=1,
    step=1
)

st.sidebar.markdown("---")
st.sidebar.write("현재 실험 조건")
st.sidebar.write(f"공간 반지름: {R}")
st.sidebar.write(f"양자 상태: n = {n}")

# -----------------------------
# 양자역학 계산
# -----------------------------
# 구형 무한 퍼텐셜 우물
# 구면대칭 상태 l=0

A = 1 / np.sqrt(2 * np.pi * R)
k = n * np.pi / R

def wavefunction(r):
    r = np.asarray(r, dtype=float)
    result = np.empty_like(r)

    mask = np.abs(r) < 1e-10

    result[mask] = A * k
    result[~mask] = (
        A * np.sin(k * r[~mask]) / r[~mask]
    )

    return result

# 반지름 방향 계산
r = np.linspace(0, R, 500)

psi = wavefunction(r)
density = psi ** 2

# 반지름별 확률 분포
radial_probability = 4 * np.pi * r**2 * density

# -----------------------------
# 에너지 계산
# -----------------------------
energy_ratio = n**2

st.markdown("## 1. 현재 양자 상태")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("양자 상태", f"n = {n}")

with col2:
    st.metric("에너지 비율", f"{energy_ratio} E₁")

with col3:
    st.metric("공간 반지름", f"{R:.1f}")

st.info(
    "현재 모델은 구형 무한 퍼텐셜 우물의 "
    "구면대칭 상태(l=0)를 계산합니다."
)

st.divider()

# -----------------------------
# 2. 파동함수 그래프
# -----------------------------
st.header("2. 파동함수")

fig1 = go.Figure()

fig1.add_trace(go.Scatter(
    x=r,
    y=psi,
    mode="lines",
    name="ψ(r)",
    line=dict(width=3)
))

fig1.add_hline(y=0, line_dash="dash")

fig1.update_layout(
    title="전자 파동함수 ψ(r)",
    xaxis_title="반지름 r",
    yaxis_title="파동함수 ψ(r)",
    template="plotly_white"
)

st.plotly_chart(fig1, use_container_width=True)

st.caption(
    "파동함수는 전자의 양자 상태를 나타내는 수학적 함수입니다. "
    "파동함수 자체가 확률을 의미하는 것은 아닙니다."
)

# -----------------------------
# 3. 확률 밀도 그래프
# -----------------------------
st.header("3. 위치별 확률 밀도")

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=r,
    y=density,
    mode="lines",
    fill="tozeroy",
    name="|ψ(r)|²",
    line=dict(width=3)
))

fig2.update_layout(
    title="위치별 확률 밀도 |ψ(r)|²",
    xaxis_title="반지름 r",
    yaxis_title="확률 밀도",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

st.caption(
    "확률 밀도는 특정 위치 근처에서 전자를 발견할 가능성이 "
    "얼마나 큰지를 나타냅니다."
)

# -----------------------------
# 4. 반지름별 확률 분포
# -----------------------------
st.header("4. 반지름별 확률 분포")

fig3 = go.Figure()

fig3.add_trace(go.Scatter(
    x=r,
    y=radial_probability,
    mode="lines",
    fill="tozeroy",
    name="P(r)",
    line=dict(width=3)
))

fig3.update_layout(
    title="반지름별 확률 분포 4πr²|ψ(r)|²",
    xaxis_title="반지름 r",
    yaxis_title="반지름별 확률 밀도",
    template="plotly_white"
)

st.plotly_chart(fig3, use_container_width=True)

st.caption(
    "반지름별 확률 분포는 중심으로부터 r만큼 떨어진 "
    "구형 껍질에서 전자를 발견할 확률을 나타냅니다."
)

# -----------------------------
# 5. 2차원 확률 밀도 단면
# -----------------------------
st.header("5. 2차원 확률 밀도 단면")

grid_size = 120

x = np.linspace(-R, R, grid_size)
y = np.linspace(-R, R, grid_size)

X, Y = np.meshgrid(x, y)
radial_distance = np.sqrt(X**2 + Y**2)

density_2d = wavefunction(
    np.clip(radial_distance, 0, R)
) ** 2

density_2d[radial_distance > R] = np.nan

fig4 = go.Figure(data=go.Heatmap(
    x=x,
    y=y,
    z=density_2d,
    colorscale="Viridis",
    colorbar=dict(title="확률 밀도")
))

fig4.update_layout(
    title="구형 공간의 XY 단면",
    xaxis_title="x",
    yaxis_title="y",
    yaxis=dict(scaleanchor="x", scaleratio=1),
    template="plotly_white"
)

st.plotly_chart(fig4, use_container_width=True)

st.caption(
    "구형 공간을 가운데에서 잘랐을 때 나타나는 "
    "확률 밀도 분포입니다."
)

# -----------------------------
# 6. 3차원 확률 밀도
# -----------------------------
st.header("6. 3차원 확률 밀도")

grid_3d = 35

axis = np.linspace(-R, R, grid_3d)

X3, Y3, Z3 = np.meshgrid(
    axis, axis, axis, indexing="ij"
)

distance_3d = np.sqrt(X3**2 + Y3**2 + Z3**2)

density_3d = wavefunction(
    np.clip(distance_3d, 0, R)
) ** 2

density_3d[distance_3d > R] = 0

fig5 = go.Figure(data=go.Isosurface(
    x=X3.flatten(),
    y=Y3.flatten(),
    z=Z3.flatten(),
    value=density_3d.flatten(),
    isomin=float(np.max(density_3d) * 0.08),
    isomax=float(np.max(density_3d) * 0.8),
    surface_count=4,
    colorscale="Viridis",
    opacity=0.5,
    caps=dict(
        x_show=False,
        y_show=False,
        z_show=False
    ),
    colorbar=dict(title="확률 밀도")
))

fig5.update_layout(
    title="3차원 전자 확률 밀도 분포",
    scene=dict(
        xaxis_title="x",
        yaxis_title="y",
        zaxis_title="z",
        aspectmode="cube"
    ),
    template="plotly_white"
)

st.plotly_chart(fig5, use_container_width=True)

st.caption(
    "확률 밀도가 같은 값을 갖는 공간의 표면을 나타냅니다. "
    "표면이 전자의 실제 궤도를 뜻하는 것은 아닙니다."
)

# -----------------------------
# 7. 양자 상태와 에너지
# -----------------------------
st.header("7. 양자 상태에 따른 에너지")

states = np.arange(1, 6)
energies = states**2

fig6 = go.Figure()

fig6.add_trace(go.Bar(
    x=states,
    y=energies,
    text=energies,
    textposition="outside",
    name="Eₙ / E₁"
))

fig6.update_layout(
    title="양자 상태에 따른 에너지 비율",
    xaxis_title="양자 상태 n",
    yaxis_title="에너지 비율 Eₙ / E₁",
    xaxis=dict(
        tickmode="array",
        tickvals=states
    ),
    template="plotly_white"
)

st.plotly_chart(fig6, use_container_width=True)

# -----------------------------
# 8. 탐구 안내
# -----------------------------
st.divider()

st.header("8. 탐구할 내용")

st.markdown("""
- 양자 상태 n이 커지면 파동함수는 어떻게 변할까?
- 확률 밀도가 0이 되는 위치는 어디일까?
- 전자를 발견할 가능성이 높은 영역은 어떻게 달라질까?
- 양자 상태가 높아지면 에너지는 어떻게 변할까?
""")

st.success(
    f"현재 n = {n} 상태의 에너지 비율은 "
    f"E{n}/E1 = {n**2} 입니다."
)

st.markdown("""
**물리학적 참고**

이 시뮬레이터는 구형 무한 퍼텐셜 우물의
구면대칭 상태(l=0)에 대한 해석적 해를 사용합니다.

실제 전자의 모든 양자 상태나 외부 환경과의 상호작용을
모두 구현한 모델은 아닙니다.
""")
