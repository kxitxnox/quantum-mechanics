
import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="Particle Lab",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Particle Lab")
st.write("구형 공간 내부에서 입자의 반사 궤적과 통과 빈도를 분석합니다.")

# -------------------------
# 1. 실험 조건 설정
# -------------------------

st.sidebar.header("실험 조건")

R = st.sidebar.slider("구의 반지름", 2.0, 10.0, 5.0, 0.5)
N = st.sidebar.slider("입자 수", 1, 100, 20)
steps = st.sidebar.slider("이동 단계 수", 100, 2000, 800, 100)
dt = st.sidebar.slider("시간 간격", 0.005, 0.05, 0.02, 0.005)
bins = st.sidebar.slider("히트맵 해상도", 20, 100, 50)

seed = st.sidebar.number_input("난수 시드", 0, 10000, 42)

# -------------------------
# 2. 입자 초기 위치와 방향
# -------------------------

def random_position(R):
    direction = np.random.normal(size=3)
    direction /= np.linalg.norm(direction)

    radius = R * np.random.random() ** (1/3)

    return direction * radius


def random_velocity():
    v = np.random.normal(size=3)
    return v / np.linalg.norm(v)


# -------------------------
# 3. 입자 운동 계산
# -------------------------

def simulate(R, N, steps, dt, seed):

    np.random.seed(seed)

    trajectories = []
    all_points = []

    for particle in range(N):

        pos = random_position(R)
        vel = random_velocity()

        path = [pos.copy()]

        for _ in range(steps):

            new_pos = pos + vel * dt

            # 구형 벽에 충돌했는지 확인
            if np.linalg.norm(new_pos) > R:

                # 벽면의 법선 벡터
                normal = new_pos / np.linalg.norm(new_pos)

                # 벽면에 위치를 투영
                new_pos = normal * R

                # 반사 법칙 적용
                vel = vel - 2 * np.dot(vel, normal) * normal

            pos = new_pos.copy()

            path.append(pos.copy())

        path = np.array(path)

        trajectories.append(path)
        all_points.append(path)

    return trajectories, np.concatenate(all_points)


# -------------------------
# 4. 시뮬레이션 실행
# -------------------------

if st.sidebar.button("시뮬레이션 실행", type="primary"):

    trajectories, points = simulate(R, N, steps, dt, seed)

    st.session_state["trajectories"] = trajectories
    st.session_state["points"] = points
    st.session_state["R"] = R

# -------------------------
# 5. 결과 출력
# -------------------------

if "points" in st.session_state:

    points = st.session_state["points"]
    trajectories = st.session_state["trajectories"]
    R = st.session_state["R"]

    st.subheader("① 입자의 3차원 이동 경로")

    fig = go.Figure()

    # 구형 공간 표시
    u = np.linspace(0, 2*np.pi, 40)
    v = np.linspace(0, np.pi, 30)

    x = R * np.outer(np.cos(u), np.sin(v))
    y = R * np.outer(np.sin(u), np.sin(v))
    z = R * np.outer(np.ones_like(u), np.cos(v))

    fig.add_trace(go.Surface(
        x=x, y=y, z=z,
        opacity=0.12,
        showscale=False,
        colorscale="Blues",
        name="구형 벽"
    ))

    # 입자들의 이동 경로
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

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("② 입자의 통과 빈도 분포")

    # XY 평면에 투영한 통과 빈도
    heat, xedges, yedges = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=bins,
        range=[[-R, R], [-R, R]]
    )

    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2

    # 구의 외부 영역은 표시하지 않음
    xx, yy = np.meshgrid(xcenters, ycenters)
    outside = xx**2 + yy**2 > R**2
    heat = heat.T
    heat[outside] = np.nan

    heat_fig = go.Figure(data=go.Heatmap(
        x=xcenters,
        y=ycenters,
        z=heat,
        colorscale="Hot",
        colorbar=dict(title="통과 횟수")
    ))

    heat_fig.update_layout(
        height=550,
        xaxis_title="X",
        yaxis_title="Y",
        yaxis=dict(scaleanchor="x", scaleratio=1)
    )

    st.plotly_chart(heat_fig, use_container_width=True)

    st.subheader("③ 실험 정보")

    col1, col2, col3 = st.columns(3)

    col1.metric("입자 수", N)
    col2.metric("기록된 위치 수", len(points))
    col3.metric("이동 단계 수", steps)

    st.info(
        "이 히트맵은 3차원 입자의 위치를 XY 평면에 투영한 "
        "통과 빈도 분포입니다. 양자역학적 확률 밀도와는 다릅니다."
    )

else:
    st.info("왼쪽에서 실험 조건을 설정하고 시뮬레이션 실행을 눌러 주세요.")
