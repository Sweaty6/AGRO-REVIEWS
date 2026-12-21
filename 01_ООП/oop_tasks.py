from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import date
from math import sqrt, acos, degrees, isclose, pi
from decimal import Decimal
from pathlib import Path
import json, secrets, string, unittest

@dataclass
class Account:
    surname: str
    number: str
    interest_percent: Decimal
    opened: date
    rubles: Decimal
    def __post_init__(self):
        self.interest_percent = Decimal(str(self.interest_percent))
        self.rubles = Decimal(str(self.rubles))
        if not self.surname.strip() or not self.number.strip() or self.rubles < 0 or self.interest_percent < 0:
            raise ValueError('Некорректные параметры счёта')
    def change_owner(self, surname):
        if not surname.strip(): raise ValueError('Фамилия пуста')
        self.surname = surname
    def deposit(self, amount):
        amount=Decimal(str(amount))
        if amount <= 0: raise ValueError('Сумма должна быть положительной')
        self.rubles += amount
    def withdraw(self, amount):
        amount=Decimal(str(amount))
        if amount <= 0 or amount>self.rubles: raise ValueError('Недостаточно средств либо неверная сумма')
        self.rubles -= amount
    def accrue_interest(self):
        self.rubles += self.rubles*self.interest_percent/Decimal(100)
    def to_usd(self, rub_per_usd):
        rate=Decimal(str(rub_per_usd))
        if rate<=0: raise ValueError('Курс должен быть положительным')
        return self.rubles/rate

@dataclass
class QuadraticEquation:
    a: float; b: float; c: float
    def solve(self):
        if self.a==0: raise ValueError('a=0: уравнение не квадратное')
        discr=self.b**2-4*self.a*self.c
        if discr<0: return ()
        if discr==0: return (-self.b/(2*self.a),)
        return tuple(sorted(((-self.b-sqrt(discr))/(2*self.a), (-self.b+sqrt(discr))/(2*self.a))))

@dataclass(frozen=True)
class ComplexNumber:
    real: float; imag: float
    def __add__(self, other): return ComplexNumber(self.real+other.real,self.imag+other.imag)
    def __sub__(self, other): return ComplexNumber(self.real-other.real,self.imag-other.imag)
    def __mul__(self, other): return ComplexNumber(self.real*other.real-self.imag*other.imag,self.real*other.imag+self.imag*other.real)

@dataclass(frozen=True)
class Vector3:
    start: tuple[float,float,float]; end: tuple[float,float,float]
    @property
    def coords(self): return tuple(b-a for a,b in zip(self.start,self.end))
    @classmethod
    def from_coords(cls, coords): return cls((0,0,0),tuple(coords))
    def __add__(self, other): return self.from_coords(tuple(a+b for a,b in zip(self.coords,other.coords)))
    def __sub__(self, other): return self.from_coords(tuple(a-b for a,b in zip(self.coords,other.coords)))
    def dot(self, other): return sum(a*b for a,b in zip(self.coords,other.coords))
    def length(self): return sqrt(self.dot(self))
    def angle_degrees(self,other):
        if not self.length() or not other.length(): raise ValueError('Угол с нулевым вектором не определён')
        return degrees(acos(max(-1.,min(1.,self.dot(other)/(self.length()*other.length())))))

class PasswordManager:
    @staticmethod
    def is_secure(p):
        return (len(p)>=10 and any(c in string.ascii_lowercase for c in p)
                and any(c in string.ascii_uppercase for c in p) and any(c.isascii() and c.isdigit() for c in p))
    @staticmethod
    def generate(length=14):
        if length<10: raise ValueError('Минимум 10 символов')
        chars=string.ascii_letters+string.digits
        while True:
            s=''.join(secrets.choice(chars) for _ in range(length))
            if PasswordManager.is_secure(s): return s

@dataclass
class Shape:
    x: float=0; y: float=0
    def move(self,dx,dy): self.x+=dx; self.y+=dy
    def area(self): raise NotImplementedError
@dataclass
class Circle(Shape):
    radius: float=1
    def area(self): return pi*self.radius**2
    def resize(self,radius):
        if radius<=0: raise ValueError
        self.radius=radius
@dataclass
class Square(Shape):
    side: float=1
    def area(self): return self.side**2
    def resize(self,side):
        if side<=0: raise ValueError
        self.side=side
@dataclass
class Rectangle(Shape):
    width: float=1; height: float=1
    def area(self): return self.width*self.height
    def resize(self,width,height):
        if width<=0 or height<=0: raise ValueError
        self.width,self.height=width,height

@dataclass
class Product:
    name: str; price: Decimal
    def __post_init__(self):
        self.price=Decimal(str(self.price))
        if self.price<0: raise ValueError
@dataclass
class Food(Product):
    shelf_life_days: int=0
@dataclass
class Appliance(Product):
    warranty_months: int=12
@dataclass
class ProductGroup:
    products: list[Product]
    def total_cost(self): return sum((p.price for p in self.products), Decimal('0'))

@dataclass
class Student:
    student_id: int; surname: str; name: str; patronymic: str; birth_date: date
    address: str; phone: str; faculty: str; course: int; group: str; gpa: float
    def scholarship(self):
        """Учебная условная шкала, т.к. в задании правила назначения не указаны."""
        return 3000 if self.gpa>=4.5 else 2000 if self.gpa>=4 else 0
    def as_record(self):
        x=asdict(self); x['birth_date']=self.birth_date.isoformat(); return x
    @classmethod
    def from_record(cls,x):
        x=x.copy(); x['birth_date']=date.fromisoformat(x['birth_date']); return cls(**x)

def export_students(students,path):
    Path(path).write_text(json.dumps([s.as_record() for s in students],ensure_ascii=False,indent=2),encoding='utf-8')
def import_students(path):
    return [Student.from_record(x) for x in json.loads(Path(path).read_text(encoding='utf-8'))]
def by_faculty(students, faculty): return [s for s in students if s.faculty==faculty]
def by_faculty_and_course(students):
    return {key:[s for s in students if (s.faculty,s.course)==key] for key in sorted({(s.faculty,s.course) for s in students})}
def born_after(students, year): return [s for s in students if s.birth_date.year>year]
def by_group(students, group): return [s for s in students if s.group==group]

def demo():
    acc=Account('Иванов','40817810000000000001',5,date(2024,9,1),10000)
    acc.deposit(2000);acc.withdraw(500);acc.accrue_interest();acc.change_owner('Петров')
    students=[Student(1,'Иванов','Иван','Иванович',date(2004,8,10),'Липецк','+79000000001','Информатика',3,'ПИ-31',4.7),
              Student(2,'Петров','Пётр','Петрович',date(2005,4,3),'Елец','+79000000002','Агрономия',2,'АГ-21',4.1),
              Student(3,'Сидорова','Анна','Игоревна',date(2006,2,1),'Липецк','+79000000003','Информатика',3,'ПИ-31',3.9)]
    path=Path(__file__).with_name('students_demo.json'); export_students(students,path)
    imported=import_students(path)
    x=Vector3.from_coords((1,2,3));y=Vector3.from_coords((3,-1,2))
    print('1. Счет:',acc.surname,acc.rubles,'RUB; USD при условном курсе 90:',round(acc.to_usd(90),2))
    print('2. Корни:',QuadraticEquation(1,-3,2).solve())
    print('3. Комплексные:',ComplexNumber(2,3)*ComplexNumber(1,-4))
    print('4. Векторы: сумма', (x+y).coords,'скалярное',x.dot(y),'угол',round(x.angle_degrees(y),2))
    print('5. Пароль:',PasswordManager.generate())
    print('6. Площади:',Circle(radius=2).area(),Square(side=3).area(),Rectangle(width=2,height=3).area())
    print('7. Группа товаров:',ProductGroup([Food('Молоко',80,7),Appliance('Чайник',2500,24)]).total_cost())
    print('8. Студенты:',len(imported),'факультет Информатика',len(by_faculty(imported,'Информатика')),
          'факультеты/курсы',list(by_faculty_and_course(imported)), 'рождены после 2004',len(born_after(imported,2004)),
          'группа ПИ-31',len(by_group(imported,'ПИ-31')),'стипендии',[s.scholarship() for s in imported])

class Tests(unittest.TestCase):
    def test_account(self):
        a=Account('А','1',10,date.today(),100);a.deposit(50);a.withdraw(25);a.accrue_interest()
        self.assertEqual(a.rubles,Decimal('137.5'))
        with self.assertRaises(ValueError): a.withdraw(1000)
    def test_quadratic(self):
        self.assertEqual(QuadraticEquation(1,-3,2).solve(),(1.,2.))
        self.assertEqual(QuadraticEquation(1,0,1).solve(),())
    def test_complex(self): self.assertEqual(ComplexNumber(1,2)*ComplexNumber(3,4),ComplexNumber(-5,10))
    def test_vector(self):
        a=Vector3.from_coords((3,4,0)); b=Vector3.from_coords((0,0,1))
        self.assertEqual(a.length(),5);self.assertEqual(a.dot(b),0);self.assertAlmostEqual(a.angle_degrees(b),90)
    def test_password(self):
        self.assertTrue(PasswordManager.is_secure(PasswordManager.generate()))
        self.assertFalse(PasswordManager.is_secure('password123'))
    def test_shapes(self):
        c=Circle(radius=2); c.move(1,2);self.assertEqual((c.x,c.y),(1,2));self.assertAlmostEqual(c.area(),4*pi)
    def test_products(self): self.assertEqual(ProductGroup([Product('a',12),Product('b',3)]).total_cost(),15)
    def test_student_json(self):
        import tempfile
        s=Student(1,'И','И','И',date(2005,1,1),'A','123','Ф',3,'Г',4.6)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.json';export_students([s],p)
            self.assertEqual(import_students(p),[s]);self.assertEqual(s.scholarship(),3000)

if __name__=='__main__': demo()