from crudPostgres import PostgresCRUD
import pytest   

postgres = PostgresCRUD()

@pytest.fixture
def db():
    connection = postgres.get_connection()
    yield connection
    connection.close()

@pytest.fixture
def created_user(db):
    with db.cursor() as cur:
         cur.execute("DELETE FROM profiles.users WHERE username = 'marclikestocode';")
         db.commit()
    created = postgres.create_user(db, "marclikestocode", "mw4725@nyu.edu", "student")
    yield created
    assert created['success'] is True

def test_get_user(db, created_user):
    fetched = postgres.get_user(db, user_id=created_user['data'])
    assert fetched['success'] is True
    assert fetched['data']['username'] == "marclikestocode"

def test_update_user(db, created_user):
    user_id = created_user['data']
    updated = postgres.update_user(db, user_id=user_id, new_data={"email": "johnprok@nyu.edu"})
    assert updated['success'] is True
    assert updated['data']['email'] == "johnprok@nyu.edu"

def test_delete_user(db, created_user):
    user_id = created_user['data']
    deleted = postgres.delete_user(db, user_id=user_id)
    assert deleted['success'] is True