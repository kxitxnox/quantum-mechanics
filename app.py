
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
st.markdown(
    "### 구형 공간 속 입자의 이동 경로와 통과 빈도 분석"
)

st.write(
    "구형 공간 안에서 입자가 이동하고 벽면에 반사되는 과정을 "
    "시뮬레이션합니다."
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
    "입자 수",
    1, 100, 20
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

seed = st.sidebar.number_input(
    "난수 시드",
    0, 10000, 42
)

# =====================================
# 3. 입자 시뮬레이션
# =====================================

def simulate(R, N, steps, dt, seed):

    rng = np.random.default_rng(seed)

    trajectories = []
    all_points = []

    for particle in range(N):

        # 초기 위치를 구 내부에서 무작위로 설정
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)

        radius = R * rng.random() ** (1/3)
        pos = direction * radius

        # 초기 속도 방향
        vel = rng.normal(size=3)
        vel /= np.linalg.norm(vel)

        path = [pos.copy()]

        for _ in range(steps):

            new_pos = pos + vel * dt

            # 구형 벽면 충돌 확인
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

                # 정확한 충돌 위치
                hit = pos + vel * collision_time

                # 벽면 법선 벡터
                normal = hit / R

                # 탄성 반사
                vel = (
                    vel
                    - 2 * np.dot(vel, normal) * normal
                )

                # 남은 시간만큼 이동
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
# 4. 시뮬레이션 실행
# =====================================

if st.button("🚀 시뮬레이션 실행", type="primary"):

    with st.spinner("입자의 이동 경로를 계산하고 있습니다..."):

        trajectories, points = simulate(
            R, N, steps, dt, seed
        )

        st.session_state["trajectories"] = trajectories
        st.session_state["points"] = points
        st.session_state["R"] = R

# =====================================
# 5. 결과 표시
# =====================================

if "points" in st.session_state:

    trajectories = st.session_state["trajectories"]
    points = st.session_state["points"]
    R = st.session_state["R"]

    # ---------------------------------
    # 3D 이동 경로
    # ---------------------------------

    st.header("① 입자의 3차원 이동 경로")

    fig = go.Figure()

    u = np.linspace(0, 2*np.pi, 40)
    v = np.linspace(0, np.pi, 30)

    x = R * np.outer(np.cos(u), np.sin(v))
    y = R * np.outer(np.sin(u), np.sin(v))
    z = R * np.outer(np.ones_like(u), np.cos(v))

    fig.add_trace(go.Surface(
        x=x,
        y=y,
        z=z,
        opacity=0.12,
        showscale=False,
        colorscale="Blues",
        name="구형 벽"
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
        height=650,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="cube"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------------------------
    # 2D 통과 빈도 히트맵
    # ---------------------------------

    st.header("② 2차원 통과 빈도 분포")

    heat, xedges, yedges = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=bins,
        range=[[-R, R], [-R, R]]
    )

    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2

    xx, yy = np.meshgrid(
        xcenters,
        ycenters
    )

    outside = xx**2 + yy**2 > R**2

    heat = heat.T
    heat[outside] = np.nan

    heat_fig = go.Figure(
        data=go.Heatmap(
            x=xcenters,
            y=ycenters,
            z=heat,
            colorscale="Hot",
            colorbar=dict(title="통과 횟수")
        )
    )

    heat_fig.update_layout(
        height=550,
        xaxis_title="X",
        yaxis_title="Y",
        yaxis=dict(
            scaleanchor="x",
            scaleratio=1
        )
    )

    st.plotly_chart(
        heat_fig,
        use_container_width=True
    )

    # ---------------------------------
    # 3D 통과 빈도 분석
    # ---------------------------------

    st.header("③ 3차원 공간 통과 빈도")

    heat3d, edges = np.histogramdd(
        points,
        bins=(20, 20, 20),
        range=[
            [-R, R],
            [-R, R],
            [-R, R]
        ]
    )

    centers = [
        (edge[:-1] + edge[1:]) / 2
        for edge in edges
    ]

    xx, yy, zz = np.meshgrid(
        *centers,
        indexing="ij"
    )

    inside = (
        xx**2 + yy**2 + zz**2 <= R**2
    )

    heat3d[~inside] = 0

    top_indices = np.unravel_index(
        np.argsort(heat3d.ravel())[-5:][::-1],
        heat3d.shape
    )

    st.write("통과 빈도가 높은 위치 TOP 5")

    for i in range(5):

        ix, iy, iz = [
            idx[i] for idx in top_indices
        ]

        st.write(
            f"{i+1}위 | "
            f"X: {centers[0][ix]:.2f}, "
            f"Y: {centers[1][iy]:.2f}, "
            f"Z: {centers[2][iz]:.2f} | "
            f"통과 횟수: "
            f"{int(heat3d[ix, iy, iz])}"
        )

    # ---------------------------------
    # 실험 정보
    # ---------------------------------

    st.header("④ 실험 정보")

    col1, col2, col3 = st.columns(3)

    col1.metric("입자 수", N)
    col2.metric("기록된 위치 수", len(points))
    col3.metric("이동 단계 수", steps)

    st.info(
        "현재 결과는 고전적인 입자의 통과 빈도입니다. "
        "양자역학적 확률 밀도와는 구분해야 합니다."
    )

else:

    st.info(
        "왼쪽에서 실험 조건을 설정하고 "
        "시뮬레이션 실행 버튼을 눌러 주세요."
    )
