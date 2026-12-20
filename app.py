
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# =====================================
# Particle Lab v5
# Quantum Mechanics + Environment
# =====================================

st.set_page_config(
    page_title="Particle Lab v5",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ Particle Lab v5")
st.subheader("환경 퍼텐셜에 따른 전자의 양자역학적 확률 분포")

st.write("""
구형 무한 퍼텐셜 우물 안에 환경 퍼텐셜을 추가하고,
슈뢰딩거 방정식을 수치적으로 풀어 전자의 상태 변화를 관찰합니다.
""")

# =====================================
# 1. 실험 설정
# =====================================

st.sidebar.header("실험 설정")

R = st.sidebar.slider(
    "구형 공간의 반지름 R",
    1.0, 10.0, 5.0, 0.5
)

n = st.sidebar.slider(
    "관찰할 양자 상태 n",
    1, 5, 1
)

st.sidebar.divider()
st.sidebar.subheader("환경 퍼텐셜")

V0 = st.sidebar.slider(
    "환경 퍼텐셜의 세기",
    -50.0, 50.0, 0.0, 1.0
)

sigma = st.sidebar.slider(
    "환경 퍼텐셜의 영향 범위",
    0.05, 0.50, 0.20, 0.01
)

st.sidebar.caption("""
양의 값: 중심을 밀어내는 퍼텐셜
음의 값: 중심으로 끌어당기는 퍼텐셜
""")

# =====================================
# 2. 수치 계산 설정
# =====================================

# 무차원 좌표 x = r/R
# [-d²/dx² + V(x)]u = epsilon*u
#
# 경계 조건:
# u(0) = u(1) = 0

N = 350

dx = 1.0 / (N + 1)

x = np.linspace(dx, 1.0 - dx, N)
r = R * x

# =====================================
# 3. 환경 퍼텐셜
# =====================================

def environment_potential(x, strength, width):
    return strength * np.exp(
        -(x**2) / (2 * width**2)
    )

V_env = environment_potential(x, V0, sigma)

# =====================================
# 4. 슈뢰딩거 방정식 풀이
# =====================================

def solve_schrodinger(potential):

    diagonal = 2.0 / dx**2 + potential

    off_diagonal = np.full(
        N - 1,
        -1.0 / dx**2
    )

    H = np.diag(diagonal)

    H += np.diag(off_diagonal, 1)
    H += np.diag(off_diagonal, -1)

    energies, vectors = np.linalg.eigh(H)

    energies = energies[:5]
    vectors = vectors[:, :5]

    # x 좌표에서 정규화:
    # integral |u(x)|² dx = 1

    for j in range(5):
        vectors[:, j] /= np.sqrt(
            np.sum(vectors[:, j]**2) * dx
        )

    return energies, vectors


# 환경이 없는 경우
V_zero = np.zeros(N)

E_free, U_free = solve_schrodinger(V_zero)

# 환경이 있는 경우
E_env, U_env = solve_schrodinger(V_env)

# 선택한 상태
index = n - 1

u = U_env[:, index].copy()
u_free = U_free[:, index].copy()

# 파동함수 부호 정렬
if np.sum(u * u_free) < 0:
    u *= -1

# =====================================
# 5. 파동함수 및 확률 계산
# =====================================

# u(x)는 무차원 반지름 좌표에서 정규화된 축약 방사형 파동함수.
#
# 실제 반지름 r에 대한 정규화된 축약 파동함수:
# u_r(r) = u(x) / sqrt(R)
#
# 전체 3차원 파동함수:
# psi(r) = u_r(r) / (r * sqrt(4*pi))

psi = u / (
    np.sqrt(R) * r * np.sqrt(4 * np.pi)
)

psi_free = u_free / (
    np.sqrt(R) * r * np.sqrt(4 * np.pi)
)

density = psi**2
density_free = psi_free**2

# 반지름별 확률 밀도:
# P(r) = |u_r(r)|² = |u(x)|²/R

radial_probability = u**2 / R
radial_probability_free = u_free**2 / R

# =====================================
# 6. 환경 퍼텐셜 그래프
# =====================================

st.divider()
st.header("1. 환경 퍼텐셜")

fig0 = go.Figure()

fig0.add_trace(go.Scatter(
    x=r,
    y=V_env,
    mode="lines",
    name="환경 퍼텐셜",
    line=dict(width=3)
))

fig0.update_layout(
    title="환경 퍼텐셜 V_env(r)",
    xaxis_title="반지름 r",
    yaxis_title="퍼텐셜 에너지 (무차원)",
    template="plotly_white"
)

st.plotly_chart(
    fig0,
    use_container_width=True,
    key="potential_graph"
)

if V0 > 0:
    st.info(
        "중심부에 양의 퍼텐셜이 있습니다. "
        "전자가 중심에 존재하는 것을 상대적으로 불리하게 만듭니다."
    )
elif V0 < 0:
    st.info(
        "중심부에 음의 퍼텐셜이 있습니다. "
        "전자가 중심에 존재하는 것을 상대적으로 유리하게 만듭니다."
    )
else:
    st.info(
        "환경 퍼텐셜이 0입니다. "
        "기본 구형 무한 퍼텐셜 우물과 같은 조건입니다."
    )

# =====================================
# 7. 에너지 준위
# =====================================

st.header("2. 양자 상태와 에너지")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("현재 양자 상태", f"n = {n}")

with col2:
    st.metric(
        "환경이 없는 에너지",
        f"{E_free[index]:.3f}"
    )

with col3:
    st.metric(
        "환경이 있는 에너지",
        f"{E_env[index]:.3f}"
    )

st.caption(
    "에너지는 ħ²/(2mR²)를 에너지 단위로 사용한 무차원 값입니다."
)

fig_energy = go.Figure()

fig_energy.add_trace(go.Scatter(
    x=np.arange(1, 6),
    y=E_free,
    mode="lines+markers",
    name="환경 없음"
))

fig_energy.add_trace(go.Scatter(
    x=np.arange(1, 6),
    y=E_env,
    mode="lines+markers",
    name="환경 있음"
))

fig_energy.update_layout(
    title="환경에 따른 에너지 준위 변화",
    xaxis_title="양자 상태 n",
    yaxis_title="에너지 (무차원)",
    template="plotly_white"
)

st.plotly_chart(
    fig_energy,
    use_container_width=True,
    key="energy_graph"
)

# =====================================
# 8. 파동함수 비교
# =====================================

st.divider()
st.header("3. 파동함수 비교")

fig1 = go.Figure()

fig1.add_trace(go.Scatter(
    x=r,
    y=psi_free,
    mode="lines",
    name="환경 없음"
))

fig1.add_trace(go.Scatter(
    x=r,
    y=psi,
    mode="lines",
    name="환경 있음"
))

fig1.update_layout(
    title="파동함수 ψ(r)",
    xaxis_title="반지름 r",
    yaxis_title="파동함수",
    template="plotly_white"
)

st.plotly_chart(
    fig1,
    use_container_width=True,
    key="wavefunction_graph"
)

# =====================================
# 9. 위치별 확률 밀도
# =====================================

st.header("4. 위치별 확률 밀도")

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=r,
    y=density_free,
    mode="lines",
    name="환경 없음"
))

fig2.add_trace(go.Scatter(
    x=r,
    y=density,
    mode="lines",
    name="환경 있음"
))

fig2.update_layout(
    title="확률 밀도 |ψ(r)|²",
    xaxis_title="반지름 r",
    yaxis_title="확률 밀도",
    template="plotly_white"
)

st.plotly_chart(
    fig2,
    use_container_width=True,
    key="density_graph"
)

# =====================================
# 10. 반지름별 확률 분포
# =====================================

st.header("5. 반지름별 확률 분포")

fig3 = go.Figure()

fig3.add_trace(go.Scatter(
    x=r,
    y=radial_probability_free,
    mode="lines",
    name="환경 없음"
))

fig3.add_trace(go.Scatter(
    x=r,
    y=radial_probability,
    mode="lines",
    name="환경 있음"
))

fig3.update_layout(
    title="반지름별 확률 분포",
    xaxis_title="반지름 r",
    yaxis_title="반지름별 확률 밀도",
    template="plotly_white"
)

st.plotly_chart(
    fig3,
    use_container_width=True,
    key="radial_probability_graph"
)

# =====================================
# 11. 2차원 확률 밀도 단면
# =====================================

st.divider()
st.header("6. 2차원 확률 밀도 단면")

grid_size = 120

axis = np.linspace(-R, R, grid_size)

X, Y = np.meshgrid(axis, axis)

distance = np.sqrt(X**2 + Y**2)
x_distance = distance / R

# 파동함수 보간
u_2d = np.interp(
    np.clip(x_distance, dx, 1.0 - dx),
    x,
    u
)

u_free_2d = np.interp(
    np.clip(x_distance, dx, 1.0 - dx),
    x,
    u_free
)

safe_distance = np.maximum(
    distance,
    R * dx
)

psi_2d = u_2d / (
    np.sqrt(R) * safe_distance * np.sqrt(4 * np.pi)
)

psi_free_2d = u_free_2d / (
    np.sqrt(R) * safe_distance * np.sqrt(4 * np.pi)
)

density_2d = psi_2d**2
density_free_2d = psi_free_2d**2

density_2d[distance >= R] = np.nan
density_free_2d[distance >= R] = np.nan

col_a, col_b = st.columns(2)

with col_a:

    st.write("환경 없음")

    fig4 = go.Figure(data=go.Heatmap(
        x=axis,
        y=axis,
        z=density_free_2d,
        colorscale="Viridis",
        colorbar=dict(title="확률 밀도")
    ))

    fig4.update_layout(
        xaxis_title="x",
        yaxis_title="y",
        yaxis=dict(
            scaleanchor="x",
            scaleratio=1
        ),
        template="plotly_white"
    )

    st.plotly_chart(
        fig4,
        use_container_width=True,
        key="heatmap_without_environment"
    )

with col_b:

    st.write("환경 있음")

    fig5 = go.Figure(data=go.Heatmap(
        x=axis,
        y=axis,
        z=density_2d,
        colorscale="Viridis",
        colorbar=dict(title="확률 밀도")
    ))

    fig5.update_layout(
        xaxis_title="x",
        yaxis_title="y",
        yaxis=dict(
            scaleanchor="x",
            scaleratio=1
        ),
        template="plotly_white"
    )

    st.plotly_chart(
        fig5,
        use_container_width=True,
        key="heatmap_with_environment"
    )

# =====================================
# 12. 3차원 확률 밀도
# =====================================

st.header("7. 3차원 확률 밀도")

st.write(
    "아래 그림은 환경이 있는 상태의 3차원 확률 밀도입니다."
)

grid3 = 35

axis3 = np.linspace(-R, R, grid3)

X3, Y3, Z3 = np.meshgrid(
    axis3,
    axis3,
    axis3,
    indexing="ij"
)

D3 = np.sqrt(X3**2 + Y3**2 + Z3**2)

x3 = D3 / R

u3 = np.interp(
    np.clip(x3, dx, 1.0 - dx),
    x,
    u
)

safe_D3 = np.maximum(
    D3,
    R * dx
)

psi3 = u3 / (
    np.sqrt(R) * safe_D3 * np.sqrt(4 * np.pi)
)

density3 = psi3**2
density3[D3 >= R] = 0

fig6 = go.Figure(data=go.Isosurface(
    x=X3.flatten(),
    y=Y3.flatten(),
    z=Z3.flatten(),
    value=density3.flatten(),
    isomin=float(np.max(density3) * 0.08),
    isomax=float(np.max(density3) * 0.8),
    surface_count=4,
    opacity=0.5,
    colorscale="Viridis",
    caps=dict(
        x_show=False,
        y_show=False,
        z_show=False
    )
))

fig6.update_layout(
    title="환경이 있는 경우의 3차원 확률 밀도",
    scene=dict(
        aspectmode="cube",
        xaxis_title="x",
        yaxis_title="y",
        zaxis_title="z"
    ),
    template="plotly_white"
)

st.plotly_chart(
    fig6,
    use_container_width=True,
    key="three_dimensional_density"
)

# =====================================
# 13. 탐구 질문
# =====================================

st.divider()

st.header("8. 탐구해 볼 내용")

st.markdown("""
1. 환경 퍼텐셜의 세기가 커지면 전자의 확률 분포는 어떻게 변할까?
2. 양의 퍼텐셜과 음의 퍼텐셜은 어떤 차이를 만들까?
3. 환경 퍼텐셜은 전자의 에너지 준위에 어떤 영향을 줄까?
4. 환경의 영향 범위가 달라지면 확률 분포도 달라질까?
5. 양자 상태가 달라지면 환경 퍼텐셜의 영향도 달라질까?
""")

st.warning("""
**모델의 한계**

이 프로그램은 환경을 정적인 외부 퍼텐셜 에너지로 모델링합니다.

환경과 전자 사이의 얽힘, 에너지 교환,
디코히런스까지 구현한 것은 아닙니다.

또한 구면대칭 상태(l=0)만 계산합니다.
""")

st.success(
    "Particle Lab v5 계산 완료! "
    "환경 퍼텐셜의 세기를 바꾸어 결과를 비교해 보세요."
)
