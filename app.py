
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# =====================================
# 1. 기본 설정
# =====================================

st.set_page_config(
    page_title="Particle Lab",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Particle Lab")
st.markdown("### Classical Mechanics × Quantum Mechanics")

st.write(
    "구형 공간 속 고전적 입자의 이동 경로와 "
    "양자역학적 확률 분포를 비교합니다."
)

# =====================================
# 2. 실험 조건
# =====================================

st.sidebar.header("실험 조건")

R = st.sidebar.slider(
    "구의 반지름",
    2.0, 10.0, 5.0, 0.5
)

N = st.sidebar.slider(
    "고전적 입자 수",
    1, 100, 50
)

steps = st.sidebar.slider(
    "이동 단계 수",
    100, 2000, 800, 100
)

dt = st.sidebar.slider(
    "시간 간격",
    0.005, 0.05, 0.02, 0.005
)

bins = st.sidebar.slider(
    "히트맵 해상도",
    20, 100, 50
)

# 양자 상태
n = st.sidebar.slider(
    "양자 상태 n",
    1, 5, 1
)

seed = st.sidebar.number_input(
    "난수 시드",
    0, 10000, 42
)

# =====================================
# 3. 고전적 입자 시뮬레이션
# =====================================

def simulate(R, N, steps, dt, seed):

    rng = np.random.default_rng(seed)

    trajectories = []
    all_points = []

    for particle in range(N):

        # 초기 위치
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)

        radius = R * rng.random() ** (1/3)
        pos = direction * radius

        # 초기 속도
        vel = rng.normal(size=3)
        vel /= np.linalg.norm(vel)

        path = [pos.copy()]

        for _ in range(steps):

            new_pos = pos + vel * dt

            if np.dot(new_pos, new_pos) > R**2:

                a = np.dot(vel, vel)
                b = 2 * np.dot(pos, vel)
                c = np.dot(pos, pos) - R**2

                discriminant = b**2 - 4*a*c

                collision_time = (
                    -b + np.sqrt(max(discriminant, 0))
                ) / (2*a)

                collision_time = np.clip(
                    collision_time, 0, dt
                )

                hit = pos + vel * collision_time

                normal = hit / R

                vel = (
                    vel
                    - 2 * np.dot(vel, normal) * normal
                )

                remaining = dt - collision_time

                pos = hit + vel * remaining

            else:
                pos = new_pos

            path.append(pos.copy())

        path = np.array(path)

        trajectories.append(path)
        all_points.append(path)

    return trajectories, np.concatenate(all_points)


# =====================================
# 4. 슈뢰딩거 방정식의 구형 공간 해
# =====================================

def quantum_state(R, n):

    # 중심에서 벽까지의 거리
    r = np.linspace(0, R, 1000)

    # 파동함수
    psi = np.zeros_like(r)

    A = 1 / np.sqrt(2 * np.pi * R)

    # r=0에서의 극한값
    psi[0] = A * n * np.pi / R

    # r이 0보다 큰 영역
    psi[1:] = (
        A * np.sin(n * np.pi * r[1:] / R)
        / r[1:]
    )

    # 확률 밀도
    probability_density = np.abs(psi)**2

    # 반지름별 확률 분포
    radial_probability = (
        4 * np.pi * r**2 * probability_density
    )

    return r, psi, probability_density, radial_probability


# =====================================
# 5. 시뮬레이션 실행
# =====================================

if st.button("🚀 시뮬레이션 실행", type="primary"):

    with st.spinner("입자의 경로를 계산하고 있습니다..."):

        trajectories, points = simulate(
            R, N, steps, dt, seed
        )

        st.session_state["trajectories"] = trajectories
        st.session_state["points"] = points
        st.session_state["run_R"] = R
        st.session_state["run_N"] = N
        st.session_state["run_steps"] = steps

# =====================================
# 6. 고전역학 결과
# =====================================

if "points" in st.session_state:

    points = st.session_state["points"]
    trajectories = st.session_state["trajectories"]
    run_R = st.session_state["run_R"]

    st.header("① 고전역학: 입자의 이동 경로")

    fig = go.Figure()

    u = np.linspace(0, 2*np.pi, 40)
    v = np.linspace(0, np.pi, 30)

    x = run_R * np.outer(np.cos(u), np.sin(v))
    y = run_R * np.outer(np.sin(u), np.sin(v))
    z = run_R * np.outer(np.ones_like(u), np.cos(v))

    fig.add_trace(go.Surface(
        x=x,
        y=y,
        z=z,
        opacity=0.12,
        showscale=False,
        colorscale="Blues"
    ))

    for path in trajectories:

        fig.add_trace(go.Scatter3d(
            x=path[:, 0],
            y=path[:, 1],
            z=path[:, 2],
            mode="lines",
            line=dict(width=2),
            showlegend=False
        ))

    fig.update_layout(
        height=600,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="cube"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    # =================================
    # 7. 고전적 반지름별 통과 빈도
    # =================================

    st.header("② 고전역학: 반지름별 통과 빈도")

    classical_r = np.linalg.norm(points, axis=1)

    radial_bins = np.linspace(0, run_R, 51)

    counts, edges = np.histogram(
        classical_r,
        bins=radial_bins
    )

    dr = edges[1] - edges[0]

    classical_distribution = (
        counts / (counts.sum() * dr)
    )

    radial_centers = (
        edges[:-1] + edges[1:]
    ) / 2

    # =================================
    # 8. 양자역학적 확률 밀도
    # =================================

    st.header("③ 양자역학: 전자의 확률 분포")

    r, psi, density, radial_probability = quantum_state(
        run_R, n
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("파동함수")

        wave_fig = go.Figure()

        wave_fig.add_trace(go.Scatter(
            x=r,
            y=psi,
            mode="lines",
            name="파동함수"
        ))

        wave_fig.update_layout(
            xaxis_title="중심으로부터의 거리 r",
            yaxis_title="파동함수 ψ",
            height=400
        )

        st.plotly_chart(
            wave_fig,
            use_container_width=True
        )

    with col2:

        st.subheader("확률 밀도")

        density_fig = go.Figure()

        density_fig.add_trace(go.Scatter(
            x=r,
            y=density,
            mode="lines",
            name="확률 밀도"
        ))

        density_fig.update_layout(
            xaxis_title="중심으로부터의 거리 r",
            yaxis_title="|ψ|²",
            height=400
        )

        st.plotly_chart(
            density_fig,
            use_container_width=True
        )

    # =================================
    # 9. 3차원 확률 분포 단면
    # =================================

    st.subheader("구형 공간의 확률 밀도 단면")

    axis = np.linspace(-run_R, run_R, 100)

    X, Y = np.meshgrid(axis, axis)

    radius_grid = np.sqrt(X**2 + Y**2)

    A = 1 / np.sqrt(2 * np.pi * run_R)

    psi_grid = np.zeros_like(radius_grid)

    mask = radius_grid > 1e-10

    psi_grid[~mask] = A * n * np.pi / run_R

    psi_grid[mask] = (
        A * np.sin(
            n * np.pi * radius_grid[mask] / run_R
        ) / radius_grid[mask]
    )

    density_grid = psi_grid**2

    density_grid[radius_grid > run_R] = np.nan

    quantum_fig = go.Figure(
        data=go.Heatmap(
            x=axis,
            y=axis,
            z=density_grid,
            colorscale="Viridis",
            colorbar=dict(title="확률 밀도")
        )
    )

    quantum_fig.update_layout(
        xaxis_title="X",
        yaxis_title="Y",
        yaxis=dict(
            scaleanchor="x",
            scaleratio=1
        ),
        height=550
    )

    st.plotly_chart(
        quantum_fig,
        use_container_width=True
    )

    # =================================
    # 10. 고전역학과 양자역학 비교
    # =================================

    st.header("④ 고전역학과 양자역학 비교")

    comparison = go.Figure()

    comparison.add_trace(go.Scatter(
        x=radial_centers,
        y=classical_distribution,
        mode="lines",
        name="고전적 통과 빈도"
    ))

    comparison.add_trace(go.Scatter(
        x=r,
        y=radial_probability,
        mode="lines",
        name="양자역학적 반지름별 확률"
    ))

    comparison.update_layout(
        title="반지름에 따른 입자 분포 비교",
        xaxis_title="중심으로부터의 거리 r",
        yaxis_title="반지름별 확률 분포",
        height=500
    )

    st.plotly_chart(
        comparison,
        use_container_width=True
    )

    # =================================
    # 11. 에너지 계산
    # =================================

    st.header("⑤ 양자 상태의 에너지")

    st.write(
        "구형 무한 퍼텐셜 우물의 구면대칭 상태에서 "
        "에너지 고유값은 다음과 같습니다."
    )

    st.latex(
        r"E_n = \frac{\hbar^2 n^2 \pi^2}{2mR^2}"
    )

    st.metric(
        "에너지 비율 (Eₙ / E₁)",
        f"{n**2}"
    )

    st.info(
        "현재 양자역학 계산은 구형 무한 퍼텐셜 우물의 "
        "구면대칭 상태(l=0)에 대한 해석적 해입니다. "
        "고전적 통과 빈도와 양자 확률은 서로 다른 물리량입니다."
    )

else:

    st.info(
        "왼쪽에서 조건을 설정하고 시뮬레이션 실행을 눌러 주세요."
    )
