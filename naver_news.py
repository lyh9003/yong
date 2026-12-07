from bs4 import BeautifulSoup
import requests
import datetime
from tqdm import tqdm
import time
import pandas as pd
import random
from openai import OpenAI, BadRequestError, NotFoundError, AuthenticationError, PermissionDeniedError
import os
from rapidfuzz import fuzz

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# gpt-4.1-nano는 2026-10 지원 종료. 모델은 OPENAI_MODEL 환경변수로 바꿀 수 있다.
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or "gpt-6.1-luna"
# 최신 모델 중 temperature/max_tokens를 받지 않는 경우 자동으로 전환
_legacy_params = True


def chat(system: str, user: str, max_tokens: int, temperature: float = 0) -> str:
    """OpenAI 호출 공통 함수. 파라미터 비호환 시 max_completion_tokens 방식으로 재시도."""
    global _legacy_params
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if _legacy_params:
        try:
            r = client.chat.completions.create(
                model=OPENAI_MODEL, messages=messages,
                temperature=temperature, max_tokens=max_tokens,
            )
            return (r.choices[0].message.content or "").strip()
        except BadRequestError as e:
            msg = str(e)
            if "max_tokens" not in msg and "temperature" not in msg:
                raise
            print(f"파라미터 비호환 → max_completion_tokens 방식으로 전환: {msg[:150]}")
            _legacy_params = False
    # 추론형 모델은 내부 추론 토큰도 한도에 포함되므로 여유를 둔다
    r = client.chat.completions.create(
        model=OPENAI_MODEL, messages=messages,
        max_completion_tokens=max_tokens + 2000,
    )
    return (r.choices[0].message.content or "").strip()


def check_openai_model() -> None:
    """시작 시 모델 사용 가능 여부 확인. 실패하면 예외로 워크플로를 실패 처리한다."""
    try:
        chat("테스트", "OK라고만 답하세요.", max_tokens=5)
        print(f"OpenAI 모델 확인 완료: {OPENAI_MODEL}")
    except (NotFoundError, AuthenticationError, PermissionDeniedError) as e:
        raise SystemExit(f"OpenAI 모델/키 사용 불가 ({OPENAI_MODEL}): {e}")

MOBILE_NEWS_PREFIX = "https://n.news.naver.com/mnews/article/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "same-origin",
    "Sec-Fetch-User": "?1",
    "Referer": "https://www.naver.com/",
}

# 세션: 쿠키 유지 + 연결 재사용
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def _warm_up_session() -> None:
    """네이버 메인을 먼저 방문해 쿠키를 획득한다."""
    try:
        SESSION.get("https://www.naver.com/", timeout=10)
        time.sleep(random.uniform(1.0, 2.0))
        SESSION.get("https://search.naver.com/search.naver?where=news&query=반도체", timeout=10)
        time.sleep(random.uniform(1.0, 2.0))
    except Exception as e:
        print(f"[워밍업 실패] {e}")


# ====== 파일 I/O ======

def load_existing_links(file_name: str) -> set:
    """기존 CSV에서 이미 수집된 링크 집합을 반환."""
    if os.path.exists(file_name):
        df = pd.read_csv(file_name, encoding='utf-8-sig', usecols=['link'])
        return set(df['link'].dropna().tolist())
    return set()


def load_existing_data(file_name: str) -> pd.DataFrame:
    if os.path.exists(file_name):
        return pd.read_csv(file_name, encoding='utf-8-sig')
    return pd.DataFrame()


def merge_and_remove_duplicates(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    if not existing_df.empty:
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset='link', keep='first').reset_index(drop=True)
        print(f"병합 완료: 최종 {len(combined)}개")
        return combined
    print(f"새 데이터만 사용: {len(new_df)}개")
    return new_df


def save_updated_data(data: pd.DataFrame, file_name: str) -> None:
    data.to_csv(file_name, encoding='utf-8-sig', index=False)
    print(f"저장 완료: {file_name}")


# ====== 크롤링 ======

def makePgNum(num: int) -> int:
    if num == 1:
        return num
    elif num == 0:
        return num + 1
    return num + 9 * (num - 1)


def makeUrl(search: str, start_pg: int, end_pg: int, start_date: str, end_date: str) -> list[str]:
    return [
        (
            f"https://search.naver.com/search.naver?where=news&sm=tab_opt"
            f"&sort=0&photo=0&field=0&pd=3&ds={start_date}&de={end_date}"
            f"&query={search}&start={makePgNum(i)}"
        )
        for i in range(start_pg, end_pg + 1)
    ]


def articles_crawler(search_page_url: str) -> list[str]:
    """네이버 뉴스 검색 결과 페이지에서 기사 링크 목록 반환."""
    resp = SESSION.get(search_page_url, timeout=10)
    html = resp.text
    soup = BeautifulSoup(html, "html.parser")

    # 봇 감지 여부 확인
    if resp.status_code != 200:
        print(f"[경고] HTTP {resp.status_code}: {search_page_url}")
        return []
    if resp.status_code == 403 or "접근이 차단" in html or "unusual traffic" in html.lower():
        print(f"[경고] 봇 감지 페이지 반환됨: {search_page_url}")
        return []

    # href에 n.news.naver.com/mnews/article 포함된 링크 수집 (프로토콜 무관)
    all_links = soup.select("a[href]")
    matched = [
        a for a in all_links
        if "n.news.naver.com/mnews/article" in a.get("href", "")
        or "news.naver.com/mnews/article" in a.get("href", "")
    ]

    if not matched:
        naver_links = [a.get("href", "") for a in all_links if "naver.com" in a.get("href", "")][:10]
        print(f"[경고] 셀렉터 매칭 0개: {search_page_url}")
        print(f"  → 페이지 내 naver.com 링크 전체: {naver_links}")

    links = set()
    for a in matched:
        href = a["href"]
        # 프로토콜 상대 URL 처리
        if href.startswith("//"):
            href = "https:" + href
        links.add(href.split("?", 1)[0])
    return sorted(links)


def crawl_article(url: str) -> dict:
    """단일 기사 URL에서 제목, 본문, 날짜, 언론사를 추출."""
    soup = BeautifulSoup(SESSION.get(url, timeout=10).text, "html.parser")

    img = soup.select_one(
        "#ct > div.media_end_head.go_trans > div.media_end_head_top > a.media_end_head_top_logo > img"
    )
    company = img.attrs['title'] if img else "정보 없음"

    title_el = soup.select_one(
        "#ct > div.media_end_head.go_trans > div.media_end_head_title > h2"
    )
    title = title_el.text.strip() if title_el else "제목 없음"

    body = soup.find("div", class_="newsct_article _article_body")
    content = body.get_text(strip=True) if body else ""

    date_el = soup.select_one("span.media_end_head_info_datestamp_time")
    news_date = date_el.attrs.get('data-date-time', "날짜 없음") if date_el else "날짜 없음"

    return {"company": company, "title": title, "content": content, "date": news_date}


# ====== GPT 처리 ======

def is_related_to_semiconductor(title: str, content_snippet: str) -> bool:
    """제목 + 본문 앞부분을 보고 반도체 산업 관련 기사인지 판단."""
    prompt = (
        "다음 기사가 반도체 산업(메모리, 파운드리, AI 반도체, 반도체 장비·소재, "
        "공급망, 지정학적 규제, 관련 기업 실적 등)과 관련이 있으면 'YES', 없으면 'NO'로만 답하세요.\n\n"
        f"제목: {title}\n"
        f"본문 앞부분: {content_snippet[:400]}"
    )
    try:
        answer = chat("반도체 산업 관련성 판단기. YES 또는 NO만 출력.", prompt, max_tokens=5, temperature=0)
        return answer.upper() == "YES"
    except Exception as e:
        print(f"관련성 판단 오류: {e}")
        return False


def get_related_keyword(title: str, keywords: list[str]) -> str | None:
    """기사 제목에 가장 잘 맞는 키워드 하나를 반환. 없으면 None."""
    prompt = (
        "다음 기사 제목과 가장 관련 있는 키워드를 아래 목록에서 딱 하나만 골라 그대로 출력하세요.\n"
        "목록에 없으면 '관련 없음'이라고만 답하세요.\n\n"
        f"제목: {title}\n\n"
        f"키워드 목록:\n" + "\n".join(keywords)
    )
    try:
        answer = chat("키워드 분류기. 키워드 하나 또는 '관련 없음'만 출력.", prompt, max_tokens=20, temperature=0)
        return None if answer == "관련 없음" else answer
    except Exception as e:
        print(f"키워드 분류 오류: {e}")
        return None


def score_importance(title: str, content_snippet: str) -> int:
    """
    기사 중요도를 1~3점으로 평가.
    3: 반도체 업계 전반에 영향을 미치는 중대 사건, 또는 삼성전자 반도체에 중대한 사건
    2: 주목할 만한 뉴스
    1: 일반 뉴스
    """
    prompt = (
        "다음 반도체 관련 기사의 중요도를 1~3점으로 평가하세요.\n\n"
        "▶ 3점 (업계 전반에 영향을 미치는 중요 뉴스):\n"
        "  - 메모리 3사(삼성전자/SK하이닉스/마이크론) 실적, 목표주가, 투자계획, 사업전략 변화\n"
        "  - 메모리 시장 전망·분석 (긍정/부정 무관)\n"
        "  - HBM, AI 반도체 시장 동향 (엔비디아·AMD·인텔 등 빅테크 포함)\n"
        "  - 공급망 위기 또는 수출규제·보조금 등 정부 정책\n"
        "  - 미국 빅테크(애플/구글/마이크로소프트/아마존/메타)의 반도체 투자·AI 전략\n\n"
        "▶ 2점 (주목할 만한 뉴스):\n"
        "  - 메모리 3사 이외 주요 반도체 기업(TSMC, 퀄컴, ARM 등) 동향\n"
        "  - 반도체 장비·소재 핵심 기업 주요 계약·실적\n"
        "  - 반도체 관련 국내 정책·산업 동향\n\n"
        "▶ 1점 (일반 뉴스):\n"
        "  - 인사·채용·마케팅·행사 관련\n"
        "  - 소규모 기업의 지엽적 뉴스\n"
        "  - 이미 보도된 내용의 단순 반복\n\n"
        f"제목: {title}\n"
        f"본문 앞부분: {content_snippet[:400]}\n\n"
        "숫자 1, 2, 3 중 하나만 출력하세요."
    )
    try:
        answer = chat("뉴스 중요도 평가기. 1, 2, 3 중 하나만 출력.", prompt, max_tokens=2, temperature=0)
        score = int(answer) if answer in ("1", "2", "3") else 1
        return score
    except Exception as e:
        print(f"중요도 평가 오류: {e}")
        return 1


def summarize_content(text: str) -> str:
    """기사 본문을 400자 이내로 요약."""
    try:
        return chat(
            "뉴스 기사 요약기.",
            f"다음 기사를 400자 이내로 요약해주세요:\n\n{text[:3000]}",
            max_tokens=1200, temperature=0.5,
        )
    except Exception as e:
        print(f"요약 오류: {e}")
        return "요약 실패"


# ====== 중복 제거 ======

def deduplicate_by_title_similarity(df: pd.DataFrame, threshold: int = 70) -> pd.DataFrame:
    """rapidfuzz로 제목 유사도 기반 중복 제거. 본문이 긴 쪽을 남긴다."""
    titles = df["title"].tolist()
    to_remove = set()

    for i in range(len(titles)):
        if i in to_remove:
            continue
        for j in range(i + 1, len(titles)):
            if j in to_remove:
                continue
            if fuzz.token_sort_ratio(titles[i], titles[j]) >= threshold:
                len_i = len(df.iloc[i]["content"])
                len_j = len(df.iloc[j]["content"])
                to_remove.add(j if len_i >= len_j else i)

    kept = df.drop(index=list(to_remove)).reset_index(drop=True)
    print(f"유사 제목 중복 제거: {len(to_remove)}개 제거 → {len(kept)}개 남음")
    return kept


# ====== 아카이브 ======

def archive_old_data(file_name: str) -> None:
    """현재달 + 전달만 메인 CSV에 유지, 그 이전 데이터는 archive/YYYYMM.csv로 이동."""
    if not os.path.exists(file_name):
        return

    df = pd.read_csv(file_name, encoding='utf-8-sig')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    now = datetime.datetime.now()
    cutoff = (now.replace(day=1) - datetime.timedelta(days=1)).replace(day=1)

    old_data = df[df['date'] < cutoff]
    new_data = df[df['date'] >= cutoff]

    if old_data.empty:
        print("아카이브할 데이터 없음")
        return

    os.makedirs('archive', exist_ok=True)
    for period, group in old_data.groupby(old_data['date'].dt.to_period('M')):
        archive_file = f"archive/{period.strftime('%Y%m')}.csv"
        group = group.copy()
        group['date'] = group['date'].dt.strftime('%Y-%m-%d')  # concat 전에 먼저 string 변환
        if os.path.exists(archive_file):
            existing = pd.read_csv(archive_file, encoding='utf-8-sig')
            group = pd.concat([existing, group]).drop_duplicates(subset='link', keep='first').reset_index(drop=True)
        group.to_csv(archive_file, encoding='utf-8-sig', index=False)
        print(f"아카이브 저장: {archive_file} ({len(group)}행)")

    new_data['date'] = new_data['date'].dt.strftime('%Y-%m-%d')
    new_data.to_csv(file_name, encoding='utf-8-sig', index=False)
    print(f"메인 CSV: {len(new_data)}행 유지 ({cutoff.strftime('%Y-%m-%d')} 이후)")


# ====== 메인 ======

def main():
    check_openai_model()
    _warm_up_session()

    file_name = "Total_Filtered_No_Comment.csv"
    archive_old_data(file_name)
    existing_links = load_existing_links(file_name)
    print(f"기존 수집 링크 수: {len(existing_links)}")

    keyword_df = pd.read_csv('keyword_org.csv', encoding='utf-8-sig')
    keywords = keyword_df['키워드'].unique().tolist()

    end_date = datetime.datetime.now().strftime("%Y.%m.%d")
    start_date = (datetime.datetime.now() - datetime.timedelta(days=31)).strftime("%Y.%m.%d")

    start_pg, end_pg = 1, 2
    all_news_df = pd.DataFrame()

    for search in keywords:
        print(f"\n=== 키워드 '{search}' ===")
        urls = makeUrl(search, start_pg, end_pg, start_date, end_date)

        # 1. 링크 수집
        raw_links = []
        for url in urls:
            raw_links.extend(articles_crawler(url))
            time.sleep(random.uniform(1.0, 2.5))

        # 2. 이미 수집된 링크 제외 (GPT 호출 전 필터링 → API 비용 절감)
        new_links = list({link for link in raw_links if link not in existing_links})
        print(f"신규 링크: {len(new_links)}개 (전체 {len(raw_links)}개 중)")
        if not new_links:
            continue

        # 3. 기사 본문 크롤링
        articles = []
        for link in tqdm(new_links, desc="기사 크롤링"):
            try:
                data = crawl_article(link)
                data["link"] = link
                articles.append(data)
            except Exception as e:
                print(f"크롤링 실패 {link}: {e}")
            time.sleep(random.uniform(0.2, 0.4))

        if not articles:
            continue

        news_df = pd.DataFrame(articles)
        news_df['관련성'] = True  # 검색어 자체가 반도체 키워드이므로 별도 필터 불필요

        # 키워드 분류 (미분류 시 검색 키워드로 대체)
        news_df['키워드'] = news_df['title'].apply(
            lambda t: get_related_keyword(t, keywords) or search
        )
        print(f"수집: {len(news_df)}개")

        # 6. 제목 유사도 중복 제거
        news_df = deduplicate_by_title_similarity(news_df)

        # 7. 요약 생성
        news_df['summary'] = news_df['content'].apply(
            lambda x: summarize_content(x) if len(x) > 10 else "내용 부족"
        )

        # 8. 중요도 평가 (1~3점)
        news_df['importance'] = news_df.apply(
            lambda r: score_importance(r['title'], r['content']), axis=1
        )
        important_count = (news_df['importance'] == 3).sum()
        print(f"중요도 평가 완료: 3점 {important_count}개 / 전체 {len(news_df)}개")

        news_df['검색어'] = search
        all_news_df = pd.concat([all_news_df, news_df], ignore_index=True)
        print(f"키워드 '{search}' 완료: {len(news_df)}개 추가")

    if all_news_df.empty:
        print("새로 수집된 기사가 없습니다.")
        return

    # 전체 링크 중복 제거 후 제목 유사도 중복 제거
    all_news_df = all_news_df.drop_duplicates(subset='link', keep='first', ignore_index=True)
    all_news_df = deduplicate_by_title_similarity(all_news_df)

    all_news_df['date'] = pd.to_datetime(all_news_df['date'], errors='coerce').dt.strftime('%Y-%m-%d')

    existing_data = load_existing_data(file_name)
    updated_data = merge_and_remove_duplicates(existing_data, all_news_df)
    save_updated_data(updated_data, file_name)


if __name__ == "__main__":
    main()
