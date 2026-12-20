
def simulate(R, N, steps, dt, seed):

    rng = np.random.default_rng(seed)

    trajectories = []
    all_points = []

    for particle in range(N):

        # 입자의 초기 위치
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)

        radius = R * rng.random() ** (1/3)
        pos = direction * radius

        # 입자의 초기 속도
        vel = rng.normal(size=3)
        vel /= np.linalg.norm(vel)

        path = [pos.copy()]

        for _ in range(steps):

            # 다음 이동 위치
            new_pos = pos + vel * dt

            if np.dot(new_pos, new_pos) > R**2:

                # |pos + vel*t|² = R²을 풀어
                # 벽에 도달하는 시간 계산
                a = np.dot(vel, vel)
                b = 2 * np.dot(pos, vel)
                c = np.dot(pos, pos) - R**2

                discriminant = b**2 - 4*a*c

                collision_time = (
                    -b + np.sqrt(max(discriminant, 0))
                ) / (2*a)

                # 충돌 지점
                collision_time = np.clip(
                    collision_time, 0, dt
                )

                hit = pos + vel * collision_time

                # 벽면의 법선 벡터
                normal = hit / R

                # 탄성 반사
                vel = vel - 2 * np.dot(vel, normal) * normal

                # 남은 시간만큼 반사된 방향으로 이동
                remaining = dt - collision_time

                pos = hit + vel * remaining

            else:
                pos = new_pos

            path.append(pos.copy())

        path = np.array(path)

        trajectories.append(path)
        all_points.append(path)

    return trajectories, np.concatenate(all_points)
